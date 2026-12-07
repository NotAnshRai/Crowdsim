/* ==========================================================================
 * crowdsim.c  --  Monte Carlo simulator for crowd-dependent payoff puzzles
 * ==========================================================================
 *
 * THE PUZZLE
 *   Every player splits C whole coins across A assets. What an asset pays
 *   depends on the share of ALL coins the whole room put into it. On ISTC
 *   Advent of Quant Day 6, for example, Snowcoins paid 5x unless more than 20%
 *   of the room's coins were in Snowcoins, in which case they "melted" and
 *   paid 0x. Players are ranked by final value, so you are really betting on
 *   what everybody else will do.
 *
 * WHAT THIS PROGRAM DOES (one --mode per question)
 *   replay       recompute a past day from the published shares and check it
 *   prior        BEFORE the reveal: probability of every regime, distribution
 *                of every asset's share, score statistics of any portfolio
 *   calibrate    approximate Bayesian computation (ABC): which crowd mixes
 *                would have produced what actually happened?
 *   optimise     search EVERY integer allocation for the best mean and the
 *                best 10th-percentile score, then sanity-check the winner
 *   sensitivity  re-optimise with other all-in and AI-answer shares
 *   test         unit tests
 *
 * BUILD
 *   gcc -O2 -std=c11 -o crowdsim crowdsim.c -lm             (single thread)
 *   gcc -O2 -std=c11 -fopenmp -o crowdsim crowdsim.c -lm    (all cores)
 *   Both builds print identical numbers: every simulated room has its own
 *   random stream, so the thread count never changes a result.
 *
 * MAP OF THE FILE
 *    1 BASICS      constants and small helpers
 *    2 RNG         xoshiro256**, normals, Marsaglia-Tsang gamma, Dirichlet,
 *                  multinomial
 *    3 GAME        assets, cliffs, rules -> multiplier table, exact thresholds
 *    4 CROWD       archetypes and the two-level Dirichlet crowd prior
 *    5 CONFIG      text-file parser and the built-in Day 6 config
 *    6 ROOMS       simulate rooms; which cliffs can YOUR coins still flip?
 *    7 SCORING     rank (ties count half) / value / relative; statistics
 *    8 REPORTING   formatting and analysis helpers shared by the modes
 *    9 MODES       replay, prior, calibrate, optimise, sensitivity
 *   10 TESTS       --mode test
 *   11 MAIN        command line
 * ========================================================================== */

#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#define OMP(...) _Pragma(#__VA_ARGS__)
#else
#define OMP(...)
#endif

/* ================================================================ 1 BASICS */

#define MAXA     8     /* assets in a game                                    */
#define MAXF     10    /* distinct cliffs -> at most 2^10 = 1024 regimes       */
#define MAXRULE  32    /* multiplier rules                                    */
#define MAXCOND  4     /* conditions per rule (joined by "and")               */
#define MAXARCH  160   /* crowd archetypes                                    */
#define MAXG     8     /* archetype groups                                    */
#define MAXPORT  64    /* portfolios given with --portfolio                   */
#define MAXCOUNT 16    /* "most common answers" listed in [observed]          */
#define MAXTOP   40    /* longest top-k list                                  */
#define MAXTOK   40    /* words per config line                               */
#define MSCALE   10000 /* multipliers are stored as integers: 1.5x -> 15000   */
#define BP       10000 /* shares in basis points: 100% -> 10000, 20% -> 2000   */
#define TAB_MAX  8192  /* largest per-room rank table (else binary search)    */
#define PI       3.14159265358979323846

/* Random-stream families: each purpose gets its own family of streams, so
 * e.g. the selection and report rooms are independent of the search rooms. */
enum {
  STREAM_PRIOR = 1,
  STREAM_SEARCH,
  STREAM_VALID,
  STREAM_ABC,
  STREAM_SENS,
  STREAM_SENS_VALID,
  STREAM_MEANS,
  STREAM_GROUPS,
  STREAM_REPORT
};

enum { SC_RANK, SC_VALUE, SC_RELATIVE };
static const char *const SCORING_NAME[] = {"rank", "value", "relative"};

static void die(const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  fputs("crowdsim: ", stderr);
  vfprintf(stderr, fmt, ap);
  fputc('\n', stderr);
  va_end(ap);
  exit(2);
}

static void *xmalloc(size_t n) {
  void *p = malloc(n ? n : 1);
  if (!p) die("out of memory (%zu bytes)", n);
  return p;
}

static void *xcalloc(size_t n, size_t size) {
  void *p = calloc(n ? n : 1, size ? size : 1);
  if (!p) die("out of memory");
  return p;
}

static void *xrealloc(void *p, size_t n) {
  void *q = realloc(p, n ? n : 1);
  if (!q) die("out of memory");
  return q;
}

static double wall_seconds(void) {
  struct timespec ts;
  timespec_get(&ts, TIME_UTC);
  return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static int n_threads(void) {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

static int streq_ci(const char *a, const char *b) {
  for (; *a && *b; a++, b++)
    if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return 0;
  return *a == *b;
}

static int prefix_ci(const char *pre, const char *s) {
  for (; *pre; pre++, s++)
    if (tolower((unsigned char)*pre) != tolower((unsigned char)*s)) return 0;
  return 1;
}

static int cmp_i64(const void *x, const void *y) {
  const int64_t a = *(const int64_t *)x, b = *(const int64_t *)y;
  return (a > b) - (a < b);
}

static int cmp_u64(const void *x, const void *y) {
  const uint64_t a = *(const uint64_t *)x, b = *(const uint64_t *)y;
  return (a > b) - (a < b);
}

/* =================================================================== 2 RNG
 * xoshiro256** (Blackman & Vigna, 2018): fast, 256 bits of state, passes
 * BigCrush. Every room (and every ABC draw) gets its OWN generator, seeded
 * from (seed, stream, index) through splitmix64. That gives
 *   - common random numbers: room r is the same room for every portfolio,
 *     so differences between portfolios are not drowned in sampling noise;
 *   - reproducibility: results never depend on thread count or order. */

typedef struct {
  uint64_t s[4];
  double spare; /* Box-Muller makes normals in pairs; keep the second */
  int has_spare;
} Rng;

static uint64_t splitmix64(uint64_t *x) {
  uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

static inline uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static inline uint64_t rng_u64(Rng *r) {
  uint64_t *s = r->s;
  const uint64_t result = rotl64(s[1] * 5, 7) * 9;
  const uint64_t t = s[1] << 17;
  s[2] ^= s[0];
  s[3] ^= s[1];
  s[1] ^= s[2];
  s[0] ^= s[3];
  s[2] ^= t;
  s[3] = rotl64(s[3], 45);
  return result;
}

static void rng_init(Rng *r, uint64_t seed, uint64_t stream, uint64_t index) {
  uint64_t x = seed, h;
  h = splitmix64(&x);
  x = h ^ (stream * 0xD1B54A32D192ED03ULL);
  h = splitmix64(&x);
  x = h ^ (index * 0x8CB92BA72F3D8DD7ULL);
  for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&x);
  r->spare = 0.0;
  r->has_spare = 0;
}

/* uniform on [0,1) and on (0,1) (the latter is safe to take a log of) */
static inline double rng_unif(Rng *r) { return (double)(rng_u64(r) >> 11) * 0x1.0p-53; }
static inline double rng_unif_pos(Rng *r) { return ((double)(rng_u64(r) >> 11) + 0.5) * 0x1.0p-53; }

static double rng_normal(Rng *r) { /* Box-Muller */
  if (r->has_spare) {
    r->has_spare = 0;
    return r->spare;
  }
  const double u = rng_unif_pos(r), v = rng_unif(r);
  const double rad = sqrt(-2.0 * log(u)), th = 2.0 * PI * v;
  r->spare = rad * sin(th);
  r->has_spare = 1;
  return rad * cos(th);
}

/* Gamma(a, 1) by Marsaglia & Tsang (2000). For a < 1 use the boost
 * Gamma(a) = Gamma(a + 1) * U^(1/a). */
static double rng_gamma(Rng *r, double a) {
  if (!(a > 0.0)) return 0.0;
  if (a < 1.0) {
    const double u = rng_unif_pos(r);
    return rng_gamma(r, a + 1.0) * pow(u, 1.0 / a);
  }
  const double d = a - 1.0 / 3.0, c = 1.0 / sqrt(9.0 * d);
  for (;;) {
    double x, v;
    do {
      x = rng_normal(r);
      v = 1.0 + c * x;
    } while (v <= 0.0);
    v = v * v * v;
    const double u = rng_unif_pos(r), x2 = x * x;
    if (u < 1.0 - 0.0331 * x2 * x2) return d * v;
    if (log(u) < 0.5 * x2 + d * (1.0 - v + log(v))) return d * v;
  }
}

/* Dirichlet(alpha): independent Gamma(alpha_i) draws, normalised. alpha_i = 0
 * gives exactly 0. If every draw underflows (all alpha tiny) one category,
 * chosen with probability proportional to alpha, gets everything. */
static void rng_dirichlet(Rng *r, const double *alpha, int k, double *out) {
  double s = 0.0;
  for (int i = 0; i < k; i++) {
    out[i] = alpha[i] > 0.0 ? rng_gamma(r, alpha[i]) : 0.0;
    s += out[i];
  }
  if (s > 0.0) {
    for (int i = 0; i < k; i++) out[i] /= s;
    return;
  }
  double tot = 0.0;
  for (int i = 0; i < k; i++)
    if (alpha[i] > 0.0) tot += alpha[i];
  double u = rng_unif(r) * tot;
  int pick = -1;
  for (int i = 0; i < k; i++) {
    out[i] = 0.0;
    if (alpha[i] > 0.0 && pick < 0) {
      if (u < alpha[i])
        pick = i;
      else
        u -= alpha[i];
    }
  }
  if (pick < 0)
    for (int i = k - 1; i >= 0 && pick < 0; i--)
      if (alpha[i] > 0.0) pick = i;
  if (pick >= 0) out[pick] = 1.0;
}

/* Multinomial(N, p) as N categorical draws. N is the coin count (100), so
 * this is cheap and obviously exact. */
static void rng_multinomial(Rng *r, int N, const double *p, int k, int *out) {
  double cum[MAXA], s = 0.0;
  for (int i = 0; i < k; i++) {
    s += p[i];
    cum[i] = s;
    out[i] = 0;
  }
  for (int t = 0; t < N; t++) {
    const double u = rng_unif(r) * s;
    int j = 0;
    while (j < k - 1 && u >= cum[j]) j++;
    out[j]++;
  }
}

/* ================================================================== 3 GAME
 * A game is a list of assets with base multipliers, plus CLIFFS ("the room's
 * share of asset X is above p%") and RULES ("if these cliffs are / are not
 * crossed, asset Y pays m"). A REGIME is the set of crossed cliffs, written as
 * a bit mask. With F cliffs there are 2^F regimes and every regime has a
 * fixed multiplier vector, so we precompute mult[regime][asset] once.
 *
 * Thresholds are decided with exact integer arithmetic. "share > p%" is
 *     BP * asset_total  >  bp * room_total        (bp = p * 100)
 * which is the spec's "100 x asset_total > pct x room_total" in basis points
 * (so thresholds like 15.5% also work). Exactly 20.0% is NOT above 20%. */

typedef struct {
  int asset;      /* whose room share is tested                            */
  int strict;     /* 1: share > pct     0: share >= pct                    */
  int64_t bp;     /* pct in basis points (20% -> 2000)                     */
  char label[32]; /* short name for reports, e.g. "melt"                   */
} Cliff;

typedef struct {
  int asset;    /* the asset whose multiplier this rule sets       */
  int64_t mult; /* new multiplier x MSCALE                         */
  int ncond;
  int cliff[MAXCOND]; /* condition c: cliff index ...                    */
  int want[MAXCOND];  /* ... must be crossed (1) or not crossed (0)      */
} Rule;

typedef struct {
  char name[96];
  int A, coins, n, scoring;
  char asset[MAXA][24];
  int64_t base[MAXA]; /* base multipliers x MSCALE                        */
  int nrule;
  Rule rule[MAXRULE];
  int F;
  Cliff cliff[MAXF];
  int64_t (*mult)[MAXA]; /* mult[regime][asset], all 2^F regimes             */
  int64_t vstep;         /* every final value is a multiple of this          */
  int vtab;              /* number of possible final values (0 = too many)   */
} Game;

static int cliff_on(const Cliff *c, int64_t asset_total, int64_t room_total) {
  const int64_t lhs = (int64_t)BP * asset_total, rhs = c->bp * room_total;
  return c->strict ? lhs > rhs : lhs >= rhs;
}

/* Regime (bit mask of crossed cliffs) of a room with these asset totals. */
static unsigned regime_of(const Game *g, const int64_t *tot, int64_t room_total) {
  unsigned mask = 0;
  for (int f = 0; f < g->F; f++)
    if (cliff_on(&g->cliff[f], tot[g->cliff[f].asset], room_total)) mask |= 1u << f;
  return mask;
}

/* Final value of allocation p in a regime, in units of coins x MSCALE, so it
 * is an exact integer and ties are exact (110.5 coins -> 1105000). */
static inline int64_t value_of(const Game *g, const int *p, unsigned mask) {
  const int64_t *m = g->mult[mask];
  int64_t v = 0;
  for (int a = 0; a < g->A; a++) v += (int64_t)p[a] * m[a];
  return v;
}

static int64_t gcd64(int64_t a, int64_t b) {
  if (a < 0) a = -a;
  if (b < 0) b = -b;
  while (b) {
    const int64_t t = a % b;
    a = b;
    b = t;
  }
  return a;
}

static void game_finish(Game *g) {
  const int nm = 1 << g->F;
  g->mult = xmalloc(sizeof *g->mult * (size_t)nm);
  for (int m = 0; m < nm; m++) {
    for (int a = 0; a < g->A; a++) g->mult[m][a] = g->base[a];
    for (int r = 0; r < g->nrule; r++) { /* in file order: the LAST match wins */
      const Rule *ru = &g->rule[r];
      int ok = 1;
      for (int c = 0; c < ru->ncond && ok; c++)
        if ((int)((m >> ru->cliff[c]) & 1) != ru->want[c]) ok = 0;
      if (ok) g->mult[m][ru->asset] = ru->mult;
    }
  }
  /* Values are sums of (whole coins x multiplier), so every value is a
   * multiple of gcd(all multipliers). If there are few possible values we
   * can afford a lookup table per room instead of a binary search. */
  int64_t step = 0, mx = 0;
  for (int m = 0; m < nm; m++)
    for (int a = 0; a < g->A; a++) {
      step = gcd64(step, g->mult[m][a]);
      if (g->mult[m][a] > mx) mx = g->mult[m][a];
    }
  g->vstep = step > 0 ? step : 1;
  const int64_t nvals = (int64_t)g->coins * mx / g->vstep + 1;
  g->vtab = (step > 0 && nvals <= TAB_MAX) ? (int)nvals : 0;
}

/* An allocation as one integer (base coins+1 digits): used for hashing,
 * de-duplication and counting identical answers. */
static uint64_t alloc_code(const int *p, int A, int coins) {
  uint64_t code = 0;
  for (int a = A - 1; a >= 0; a--) code = code * (uint64_t)(coins + 1) + (uint64_t)p[a];
  return code;
}

static void alloc_decode(uint64_t code, int A, int coins, int *p) {
  for (int a = 0; a < A; a++) {
    p[a] = (int)(code % (uint64_t)(coins + 1));
    code /= (uint64_t)(coins + 1);
  }
}

/* ================================================================= 4 CROWD
 * The crowd is a mixture of ARCHETYPES: an AI answer copied exactly, the same
 * answer tweaked, all-in on one asset, the equal split, random players, ...
 * Archetypes belong to GROUPS (ai, allin, human, random). Uncertainty about
 * the crowd is explicit and has two levels, drawn afresh for every room:
 *   group shares       g ~ Dirichlet(conc_groups x prior group shares)
 *   inside each group  u ~ Dirichlet(conc_within x prior archetype weights)
 *   weight of archetype k  =  g[group of k] x u[k]
 * Each of the n players then picks an archetype with those weights and draws
 * an allocation from it. Small concentrations mean "I am unsure": rooms then
 * differ a lot from each other. */

enum { K_EXACT, K_JITTER, K_DIRICH, K_RANDOM };
static const char *const KIND_NAME[] = {"exact", "jitter", "dirich", "random"};

typedef struct {
  char name[40];
  int group, kind;
  double weight;     /* prior weight inside its group (relative)          */
  double param;      /* jitter: sd in coins; dirich/random: concentration */
  int alloc[MAXA];   /* the allocation it copies or centres on            */
  double mean[MAXA]; /* E[coins in asset a] (for the ABC pre-screen)      */
  double m2[MAXA];   /* E[(coins in asset a)^2]                           */
} Arch;

typedef struct {
  int G;
  char gname[MAXG][24];
  double gmean[MAXG]; /* prior mean share of the room in each group        */
  double conc_groups, conc_within;
  double ai_w_exact, ai_w_jitter, ai_sd; /* settings for 'ai' lines         */
  int ai_group, allin_group;
  int NA;
  Arch arch[MAXARCH];
  int gsize[MAXG], gmember[MAXG][MAXARCH]; /* filled by crowd_finish          */
} Crowd;

/* A crowd MIX: group shares g[] and, inside each group, archetype shares u[]
 * (indexed by archetype; u sums to 1 within each group). A MixDist holds the
 * Dirichlet parameters it is drawn from. If a level has no uncertainty
 * (concentration <= 0, or a one-archetype group) it is "fixed" and the
 * parameters are simply the fixed shares. */
typedef struct {
  double g[MAXG], u[MAXARCH];
} Mix;

typedef struct {
  double ga[MAXG], ua[MAXARCH];
  int fix_g, fix_u[MAXG];
} MixDist;

static void mixdist_prior(const Crowd *c, MixDist *d) {
  double gs = 0.0;
  for (int g = 0; g < c->G; g++) gs += c->gmean[g];
  d->fix_g = !(c->conc_groups > 0);
  for (int g = 0; g < c->G; g++) d->ga[g] = (d->fix_g ? 1.0 : c->conc_groups) * c->gmean[g] / gs;
  for (int g = 0; g < c->G; g++) {
    const int k = c->gsize[g];
    double ws = 0.0;
    for (int j = 0; j < k; j++) ws += c->arch[c->gmember[g][j]].weight;
    d->fix_u[g] = !(c->conc_within > 0) || k <= 1;
    for (int j = 0; j < k; j++)
      d->ua[c->gmember[g][j]] = (d->fix_u[g] ? 1.0 : c->conc_within) * c->arch[c->gmember[g][j]].weight / ws;
  }
}

static void mix_draw(const Crowd *c, const MixDist *d, Rng *r, Mix *x) {
  double a[MAXARCH], p[MAXARCH];
  memset(x, 0, sizeof *x);
  if (d->fix_g)
    memcpy(x->g, d->ga, sizeof x->g);
  else
    rng_dirichlet(r, d->ga, c->G, x->g);
  for (int g = 0; g < c->G; g++) {
    const int k = c->gsize[g], *idx = c->gmember[g];
    if (k == 0) continue;
    for (int j = 0; j < k; j++) a[j] = d->ua[idx[j]];
    if (d->fix_u[g])
      memcpy(p, a, sizeof(double) * (size_t)k);
    else
      rng_dirichlet(r, a, k, p);
    for (int j = 0; j < k; j++) x->u[idx[j]] = p[j];
  }
}

/* weight of archetype k = share of its group x its share inside the group */
static void mix_to_weights(const Crowd *c, const Mix *x, double *w) {
  double total = 0.0;
  for (int k = 0; k < c->NA; k++) w[k] = 0.0;
  for (int g = 0; g < c->G; g++)
    for (int j = 0; j < c->gsize[g]; j++) {
      const int k = c->gmember[g][j];
      w[k] = x->g[g] * x->u[k];
      total += w[k];
    }
  if (total > 0)
    for (int k = 0; k < c->NA; k++) w[k] /= total;
}

static void crowd_draw_weights(const Crowd *c, Rng *r, double *w) {
  MixDist d;
  Mix x;
  mixdist_prior(c, &d);
  mix_draw(c, &d, r, &x);
  mix_to_weights(c, &x, w);
}

/* Largest-remainder rounding: scale x to sum `total`, floor every entry, then
 * give the leftover coins to the largest fractional parts (ties: lower index).
 * An entry that is exactly 0 never receives a coin. */
static void round_to_total(const double *x, int k, int total, int *out) {
  double s = 0.0, frac[MAXA];
  for (int i = 0; i < k; i++) s += x[i];
  int used = 0;
  for (int i = 0; i < k; i++) {
    const double y = x[i] * total / s;
    out[i] = (int)floor(y);
    frac[i] = y - out[i];
    used += out[i];
  }
  while (used < total) {
    int best = 0;
    for (int i = 1; i < k; i++)
      if (frac[i] > frac[best]) best = i;
    out[best]++;
    frac[best] = -1.0;
    used++;
  }
  while (used > total) { /* only reachable through floating-point round-off */
    int big = 0;
    for (int i = 1; i < k; i++)
      if (out[i] > out[big]) big = i;
    out[big]--;
    used--;
  }
}

/* One player's allocation from an archetype. */
static void arch_draw(const Arch *ar, int A, int coins, Rng *r, int *out) {
  switch (ar->kind) {
  case K_EXACT: memcpy(out, ar->alloc, sizeof(int) * (size_t)A); return;
  case K_JITTER: { /* people tweak the AI's numbers but rarely add an asset */
    double x[MAXA], s = 0.0;
    for (int a = 0; a < A; a++) {
      x[a] = 0.0;
      if (ar->alloc[a] > 0) {
        x[a] = ar->alloc[a] + ar->param * rng_normal(r);
        if (x[a] < 0.0) x[a] = 0.0;
      }
      s += x[a];
    }
    if (s <= 0.0)
      memcpy(out, ar->alloc, sizeof(int) * (size_t)A);
    else
      round_to_total(x, A, coins, out);
    return;
  }
  default: { /* K_DIRICH / K_RANDOM: Dirichlet shares, then whole coins */
    double alpha[MAXA], p[MAXA];
    for (int a = 0; a < A; a++)
      alpha[a] = ar->kind == K_RANDOM ? ar->param : ar->param * ar->alloc[a] / coins;
    rng_dirichlet(r, alpha, A, p);
    rng_multinomial(r, coins, p, A, out);
    return;
  }
  }
}

static void crowd_finish(Crowd *c, int A, int coins) {
  for (int g = 0; g < c->G; g++) c->gsize[g] = 0;
  for (int k = 0; k < c->NA; k++) {
    Arch *ar = &c->arch[k];
    if (ar->weight > 0) c->gmember[ar->group][c->gsize[ar->group]++] = k;
    if (ar->kind == K_EXACT) {
      for (int a = 0; a < A; a++) {
        ar->mean[a] = ar->alloc[a];
        ar->m2[a] = (double)ar->alloc[a] * ar->alloc[a];
      }
      continue;
    }
    /* first two moments by simulation (fixed seed, so always the same) */
    Rng r;
    rng_init(&r, 12345, STREAM_MEANS, (uint64_t)k);
    double s[MAXA] = {0}, s2[MAXA] = {0};
    int out[MAXA];
    const int N = 20000;
    for (int i = 0; i < N; i++) {
      arch_draw(ar, A, coins, &r, out);
      for (int a = 0; a < A; a++) {
        s[a] += out[a];
        s2[a] += (double)out[a] * out[a];
      }
    }
    for (int a = 0; a < A; a++) {
      ar->mean[a] = s[a] / N;
      ar->m2[a] = s2[a] / N;
    }
  }
}

/* ================================================================ 5 CONFIG
 * One text file per day with three sections: [game], [crowd], [observed].
 * The built-in config below is Day 6; `crowdsim --dump-config` prints it,
 * and days/day06.cfg in the repository is exactly that output. */

static const char *const DAY6_CONFIG[] = {
    "# ======================================================================",
    "#  crowdsim config: ISTC Advent of Quant, Day 6",
    "#  \"North Pole Commodity Exchange\"",
    "#",
    "#  [game]      the rules: assets, multipliers, cliffs     (fixed for the day)",
    "#  [crowd]     who you play against: archetypes + prior   (edit every night)",
    "#  [observed]  what actually happened                     (after the reveal)",
    "#",
    "#  Anything after '#' is a comment. Allocations are written in asset",
    "#  order: 53/0/42/0/5 = Candy/Reindeer/Toy/Snowcoins/Insurance.",
    "# ======================================================================",
    "",
    "[game]",
    "name     Day 6 - North Pole Commodity Exchange",
    "coins    100        # every player splits exactly 100 whole coins",
    "players  470        # room size n (override with --n)",
    "scoring  rank       # rank | value | relative (override with --scoring)",
    "",
    "# asset  <name>  <base multiplier>",
    "asset  Candy      1.5",
    "asset  Reindeer   1",
    "asset  Toy        3",
    "asset  Snowcoins  5",
    "asset  Insurance  0",
    "",
    "# Short names for the cliffs, used in the reports.",
    "# share = coins the whole room put in the asset / all coins invested",
    "label  melt       = Snowcoins > 20",
    "label  toy_crowd  = Toy > 25",
    "label  ins_crowd  = Insurance > 15",
    "label  stampede   = Reindeer > 40",
    "",
    "# rule <asset> = <multiplier> if <condition> [and <condition> ...]",
    "#   condition: <asset> <op> <percent>, op is one of  >  >=  <  <=",
    "#   Rules apply in order; the LAST rule that matches wins.",
    "#   Thresholds are exact: \"> 20\" is false at exactly 20.0%.",
    "rule  Reindeer  = 2    if Reindeer > 40",
    "rule  Toy       = 0.5  if Toy > 25",
    "rule  Snowcoins = 0    if Snowcoins > 20",
    "rule  Insurance = 4    if Snowcoins > 20",
    "rule  Insurance = 2    if Snowcoins > 20 and Insurance > 15",
    "",
    "[crowd]",
    "# 1. Groups: prior mean share of the room in each group of archetypes.",
    "group  ai      0.55     # answers taken from an AI chat, exact or tweaked",
    "group  allin   0.125    # everything on one asset (past days: 10-15%)",
    "group  human   0.20     # hand-made diversified answers",
    "group  random  0.125    # no real plan",
    "",
    "conc_groups  40   # Dirichlet concentration of the group shares (higher = surer)",
    "conc_within  20   # concentration of archetype weights inside each group",
    "",
    "# 2. AI answers. Each 'ai' line adds an exact copy and a tweaked copy",
    "#    (Gaussian noise, sd = ai_sd coins, on the non-zero entries, re-rounded).",
    "ai_weights  1 3   # relative weight of the exact copy and of the tweaked copy",
    "ai_sd       6",
    "#   name             C/R/T/S/I",
    "ai  chatgpt_1p       0/0/16/42/42      # one prompt",
    "ai  gemini_1p        25/0/25/20/30",
    "ai  claude_1p        65/0/15/10/10",
    "ai  chatgpt_np_a     5/0/26/29/40      # several prompts",
    "ai  chatgpt_np_b     3/0/52/10/35",
    "ai  chatgpt_np_c     0/0/13/0/87",
    "ai  gemini_np_a      0/0/20/35/45",
    "ai  gemini_np_b      0/0/20/32/48",
    "ai  claude_np        35/0/10/25/30",
    "ai  other_np         0/0/70/15/15",
    "ai  iter_a           60/0/20/15/5      # players who iterated between AIs",
    "ai  iter_b           64/0/25/10/1",
    "ai  iter_c           66/0/23/11/0",
    "ai  iter_d           53/0/42/0/5",
    "",
    "# 3. All-in players: weight of each asset inside the 'allin' group.",
    "#       C    R    T    S    I",
    "allin   0.15 0.10 0.20 0.30 0.25",
    "",
    "# 4. Everyone else: arch <name> <group> <weight> <kind> <allocation> [param]",
    "#    exact   copy the allocation",
    "#    jitter  Gaussian noise (sd = param coins) on the non-zero entries, re-rounded",
    "#    dirich  Dirichlet-multinomial centred on the allocation (param = concentration)",
    "#    random  Dirichlet(param,...,param), then multinomial to 100 coins (allocation -)",
    "arch  diversified_a   human   1    jitter  20/0/30/20/30   5",
    "arch  diversified_b   human   1    jitter  30/0/30/20/20   5",
    "arch  diversified_c   human   1    jitter  40/0/25/20/15   5",
    "arch  equal_split     human   0.3  exact   20/20/20/20/20",
    "arch  candy_heavy     human   1    dirich  60/2/20/12/6    25",
    "arch  insurance_tilt  human   0.5  dirich  10/0/25/5/60    20",
    "arch  snow_tilt       human   0.5  dirich  10/5/15/60/10   20",
    "arch  uniform         random  1    random  -               1",
    "",
    "[observed]",
    "# Day 6 results (used by --mode replay and --mode calibrate).",
    "players     470",
    "share       21.4  6.1  25.9  20.6  25.9   # % of all coins in each asset",
    "average     21    6    26    21    26     # average allocation per player",
    "count       0/0/0/0/100  18     # most common answers and how many sent them",
    "count       0/0/0/100/0  17",
    "count       0/0/100/0/0   8",
    "count       0/100/0/0/0   5",
    "count       0/0/30/0/70   4",
    "others_max  4                   # every other answer: at most 4 players",
    "best        0/0/0/0/100  200  18          # best plan, its value, players",
    "myplan      53/0/42/0/5",
    "myvalue     110.5",
    "myrank      190",
    "myscore     59.5",
    NULL};

typedef struct {
  int have, n;
  int have_share;
  int64_t share_bp[MAXA];  /* published shares in basis points (21.4% -> 2140) */
  double share_half[MAXA]; /* rounding half-width in basis points (0.05% -> 5)  */
  int have_avg;
  double avg[MAXA];
  int ncount;
  int count_alloc[MAXCOUNT][MAXA], count_n[MAXCOUNT];
  uint64_t count_code[MAXCOUNT];
  int others_max; /* every unlisted answer had <= this many players   */
  int have_my, my[MAXA], have_myvalue, myrank;
  double myvalue, myscore, myscore_half;
  int have_best, best[MAXA], bestcount;
  double bestvalue;
} Observed;

typedef struct {
  Game g;
  Crowd c;
  Observed o;
  char source[200];
} Config;

static char *next_token(char **cursor) {
  char *s = *cursor;
  while (*s && isspace((unsigned char)*s)) s++;
  if (!*s) {
    *cursor = s;
    return NULL;
  }
  char *start = s;
  while (*s && !isspace((unsigned char)*s)) s++;
  if (*s) *s++ = 0;
  *cursor = s;
  return start;
}

static int tokenize(char *line, char **tok) {
  int n = 0;
  char *cur = line, *t;
  while ((t = next_token(&cur)) != NULL) {
    if (n == MAXTOK) return -1;
    tok[n++] = t;
  }
  return n;
}

/* Put spaces around runs of < > = so "Toy>25" and "Toy > 25" read the same. */
static void space_ops(const char *in, char *out, size_t cap) {
  size_t k = 0;
  for (const char *p = in; *p && k + 4 < cap; p++) {
    const int op = strchr("<>=", *p) != NULL;
    const int prev = p > in && strchr("<>=", p[-1]) != NULL && p[-1] != 0;
    const int next = p[1] && strchr("<>=", p[1]) != NULL;
    if (op && !prev) out[k++] = ' ';
    out[k++] = *p;
    if (op && !next) out[k++] = ' ';
  }
  out[k] = 0;
}

/* Exact decimal -> scaled integer ("1.5" with 4 decimals -> 15000). A
 * trailing x or % is allowed. Returns the number of decimals written, or -1. */
static int parse_fixed(const char *s, int decimals, int64_t *out) {
  int64_t ip = 0, fp = 0;
  int nd = 0, digits = 0;
  const char *p = s;
  while (isdigit((unsigned char)*p)) {
    ip = ip * 10 + (*p++ - '0');
    digits++;
    if (ip > 1000000000000LL) return -1;
  }
  if (*p == '.') {
    p++;
    while (isdigit((unsigned char)*p)) {
      if (nd < decimals)
        fp = fp * 10 + (*p - '0');
      else if (*p != '0')
        return -1; /* more precision than we store */
      nd++;
      digits++;
      p++;
    }
  }
  if (*p == 'x' || *p == 'X' || *p == '%') p++;
  if (*p || !digits) return -1;
  for (int i = nd < decimals ? nd : decimals; i < decimals; i++) fp *= 10;
  int64_t scale = 1;
  for (int i = 0; i < decimals; i++) scale *= 10;
  *out = ip * scale + fp;
  return nd;
}

static long parse_long(const char *s, long lo, long hi, const char *where, const char *what) {
  char *end;
  const long v = strtol(s, &end, 10);
  if (end == s || *end || v < lo || v > hi)
    die("%s: %s must be a whole number in [%ld, %ld], got '%s'", where, what, lo, hi, s);
  return v;
}

static double parse_double(const char *s, const char *where, const char *what) {
  char *end;
  const double v = strtod(s, &end);
  if (end != s && (*end == 'x' || *end == 'X' || *end == '%')) end++;
  if (end == s || *end || !isfinite(v)) die("%s: %s must be a number, got '%s'", where, what, s);
  return v;
}

static int decimals_of(const char *s) {
  const char *d = strchr(s, '.');
  int k = 0;
  if (d)
    for (d++; isdigit((unsigned char)*d); d++) k++;
  return k;
}

/* "53/0/42/0/5" -> {53,0,42,0,5}. 0 ok, -1 bad format, -2 wrong total. */
static int parse_alloc(const char *s, int A, int coins, int *out) {
  int k = 0;
  const char *p = s;
  for (;;) {
    if (!isdigit((unsigned char)*p) || k >= A) return -1;
    long v = 0;
    while (isdigit((unsigned char)*p)) {
      v = v * 10 + (*p++ - '0');
      if (v > coins) return -2;
    }
    out[k++] = (int)v;
    if (!*p) break;
    if (*p++ != '/') return -1;
  }
  if (k != A) return -1;
  int sum = 0;
  for (int a = 0; a < A; a++) sum += out[a];
  return sum == coins ? 0 : -2;
}

static void need_alloc(const Game *g, const char *s, int *out, const char *where) {
  const int e = parse_alloc(s, g->A, g->coins, out);
  if (e == -1) die("%s: '%s' is not %d whole numbers separated by '/'", where, s, g->A);
  if (e == -2) die("%s: '%s' does not add up to %d coins", where, s, g->coins);
}

static int is(const char *a, const char *b) { return streq_ci(a, b); }

/* Asset by name: exact match, or a unique prefix ("Snow" for "Snowcoins"). */
static int find_asset(const Game *g, const char *name) {
  for (int a = 0; a < g->A; a++)
    if (streq_ci(g->asset[a], name)) return a;
  int hit = -1;
  for (int a = 0; a < g->A; a++)
    if (prefix_ci(name, g->asset[a])) {
      if (hit >= 0) return -2;
      hit = a;
    }
  return hit;
}

static int need_asset(const Game *g, const char *name, const char *where) {
  const int a = find_asset(g, name);
  if (a == -2) die("%s: '%s' matches more than one asset", where, name);
  if (a < 0) die("%s: unknown asset '%s' (declare assets first)", where, name);
  return a;
}

static void pct_str(int64_t bp, char *buf, size_t sz) {
  if (bp % 100 == 0)
    snprintf(buf, sz, "%lld%%", (long long)(bp / 100));
  else
    snprintf(buf, sz, "%.2f%%", (double)bp / 100.0);
}

static int get_cliff(Game *g, int asset, int strict, int64_t bp) {
  for (int f = 0; f < g->F; f++)
    if (g->cliff[f].asset == asset && g->cliff[f].strict == strict && g->cliff[f].bp == bp) return f;
  if (g->F >= MAXF) return -1;
  Cliff *c = &g->cliff[g->F];
  char pb[24], lab[64];
  c->asset = asset;
  c->strict = strict;
  c->bp = bp;
  pct_str(bp, pb, sizeof pb);
  snprintf(lab, sizeof lab, "%.12s%s%s", g->asset[asset], strict ? ">" : ">=", pb);
  size_t L = strlen(lab);
  if (L >= sizeof c->label) L = sizeof c->label - 1;
  memcpy(c->label, lab, L);
  c->label[L] = 0;
  return g->F++;
}

/* "<asset> <op> <pct>" -> (cliff, want). "<=" and "<" are stored as the
 * negation of ">" and ">=", so each threshold is one cliff. */
static void parse_cond(Game *g, char **t, int *cliff, int *want, const char *where) {
  const int a = need_asset(g, t[0], where);
  int strict, neg;
  if (!strcmp(t[1], ">"))
    strict = 1, neg = 0;
  else if (!strcmp(t[1], ">="))
    strict = 0, neg = 0;
  else if (!strcmp(t[1], "<="))
    strict = 1, neg = 1;
  else if (!strcmp(t[1], "<"))
    strict = 0, neg = 1;
  else
    die("%s: unknown comparison '%s' (use > >= < <=)", where, t[1]);
  int64_t bp;
  if (parse_fixed(t[2], 2, &bp) < 0 || bp > BP)
    die("%s: '%s' is not a percentage in [0, 100] with at most 2 decimals", where, t[2]);
  const int f = get_cliff(g, a, strict, bp);
  if (f < 0) die("%s: more than %d different cliffs", where, MAXF);
  *cliff = f;
  *want = !neg;
}

static void parse_game_line(Config *cf, char **t, int nt, const char *where) {
  Game *g = &cf->g;
  if (is(t[0], "name")) {
    size_t len = 0;
    g->name[0] = 0;
    for (int i = 1; i < nt; i++) {
      const int w = snprintf(g->name + len, sizeof g->name - len, "%s%s", i > 1 ? " " : "", t[i]);
      if (w < 0 || (size_t)w >= sizeof g->name - len) break;
      len += (size_t)w;
    }
  } else if (is(t[0], "coins")) {
    if (nt != 2) die("%s: expected 'coins <whole number>'", where);
    g->coins = (int)parse_long(t[1], 1, 1000, where, "coins");
  } else if (is(t[0], "players")) {
    if (nt != 2) die("%s: expected 'players <n>'", where);
    g->n = (int)parse_long(t[1], 2, 10000000, where, "players");
  } else if (is(t[0], "scoring")) {
    if (nt != 2) die("%s: expected 'scoring rank|value|relative'", where);
    if (is(t[1], "rank"))
      g->scoring = SC_RANK;
    else if (is(t[1], "value"))
      g->scoring = SC_VALUE;
    else if (is(t[1], "relative"))
      g->scoring = SC_RELATIVE;
    else
      die("%s: scoring must be rank, value or relative", where);
  } else if (is(t[0], "asset")) {
    if (nt != 3) die("%s: expected 'asset <name> <base multiplier>'", where);
    if (g->A >= MAXA) die("%s: at most %d assets", where, MAXA);
    for (int a = 0; a < g->A; a++)
      if (streq_ci(g->asset[a], t[1])) die("%s: asset '%s' defined twice", where, t[1]);
    if (strlen(t[1]) >= sizeof g->asset[0]) die("%s: asset name too long", where);
    strcpy(g->asset[g->A], t[1]);
    if (parse_fixed(t[2], 4, &g->base[g->A]) < 0)
      die("%s: bad multiplier '%s' (e.g. 1.5, at most 4 decimals)", where, t[2]);
    g->A++;
  } else if (is(t[0], "label")) {
    if (nt != 6 || strcmp(t[2], "=")) die("%s: expected 'label <name> = <asset> > <percent>'", where);
    int f, want;
    parse_cond(g, t + 3, &f, &want, where);
    if (!want) die("%s: a label must use > or >=", where);
    snprintf(g->cliff[f].label, sizeof g->cliff[f].label, "%s", t[1]);
  } else if (is(t[0], "rule")) {
    if (nt < 8 || strcmp(t[2], "=") || !is(t[4], "if"))
      die("%s: expected 'rule <asset> = <mult> if <asset> > <percent> [and ...]'", where);
    if (g->nrule >= MAXRULE) die("%s: at most %d rules", where, MAXRULE);
    Rule *ru = &g->rule[g->nrule];
    ru->asset = need_asset(g, t[1], where);
    if (parse_fixed(t[3], 4, &ru->mult) < 0) die("%s: bad multiplier '%s'", where, t[3]);
    ru->ncond = 0;
    for (int i = 5;;) {
      if (i + 3 > nt) die("%s: incomplete condition", where);
      if (ru->ncond >= MAXCOND) die("%s: at most %d conditions per rule", where, MAXCOND);
      parse_cond(g, t + i, &ru->cliff[ru->ncond], &ru->want[ru->ncond], where);
      ru->ncond++;
      i += 3;
      if (i == nt) break;
      if (!is(t[i], "and")) die("%s: join conditions with 'and'", where);
      i++;
    }
    g->nrule++;
  } else {
    die("%s: unknown [game] key '%s'", where, t[0]);
  }
}

static int find_group(const Crowd *c, const char *name) {
  for (int g = 0; g < c->G; g++)
    if (streq_ci(c->gname[g], name)) return g;
  return -1;
}

static void add_arch(Crowd *c, const char *name, int group, double weight, int kind, const int *alloc, int A,
                     double param, const char *where) {
  if (c->NA >= MAXARCH) die("%s: at most %d archetypes", where, MAXARCH);
  for (int k = 0; k < c->NA; k++)
    if (streq_ci(c->arch[k].name, name)) die("%s: archetype '%s' defined twice", where, name);
  if (weight < 0) die("%s: weights cannot be negative", where);
  Arch *ar = &c->arch[c->NA++];
  memset(ar, 0, sizeof *ar);
  snprintf(ar->name, sizeof ar->name, "%s", name);
  ar->group = group;
  ar->weight = weight;
  ar->kind = kind;
  ar->param = param;
  memcpy(ar->alloc, alloc, sizeof(int) * (size_t)A);
}

static int group_or_die(Crowd *c, int preset, const char *dflt, const char *where) {
  const int g = preset >= 0 ? preset : find_group(c, dflt);
  if (g < 0) die("%s: declare 'group %s <share>' first", where, dflt);
  return g;
}

static void parse_crowd_line(Config *cf, char **t, int nt, const char *where) {
  Crowd *c = &cf->c;
  const Game *g = &cf->g;
  char nm[64];
  if (g->A == 0) die("%s: [game] (with its assets) must come before [crowd]", where);
  if (is(t[0], "group")) {
    if (nt != 3) die("%s: expected 'group <name> <prior mean share>'", where);
    if (c->G >= MAXG) die("%s: at most %d groups", where, MAXG);
    if (find_group(c, t[1]) >= 0) die("%s: group '%s' defined twice", where, t[1]);
    snprintf(c->gname[c->G], sizeof c->gname[0], "%s", t[1]);
    c->gmean[c->G] = parse_double(t[2], where, "group share");
    if (c->gmean[c->G] < 0) die("%s: group share cannot be negative", where);
    c->G++;
  } else if (is(t[0], "conc_groups") && nt == 2) {
    c->conc_groups = parse_double(t[1], where, "conc_groups");
  } else if (is(t[0], "conc_within") && nt == 2) {
    c->conc_within = parse_double(t[1], where, "conc_within");
  } else if (is(t[0], "ai_sd") && nt == 2) {
    c->ai_sd = parse_double(t[1], where, "ai_sd");
  } else if (is(t[0], "ai_weights")) {
    if (nt != 3) die("%s: expected 'ai_weights <exact> <tweaked>'", where);
    c->ai_w_exact = parse_double(t[1], where, "weight");
    c->ai_w_jitter = parse_double(t[2], where, "weight");
  } else if (is(t[0], "ai_group") && nt == 2) {
    c->ai_group = group_or_die(c, -1, t[1], where);
  } else if (is(t[0], "allin_group") && nt == 2) {
    c->allin_group = group_or_die(c, -1, t[1], where);
  } else if (is(t[0], "ai")) {
    if (nt != 3) die("%s: expected 'ai <name> <allocation>'", where);
    c->ai_group = group_or_die(c, c->ai_group, "ai", where);
    int al[MAXA] = {0};
    need_alloc(g, t[2], al, where);
    if (c->ai_w_exact > 0) add_arch(c, t[1], c->ai_group, c->ai_w_exact, K_EXACT, al, g->A, 0, where);
    if (c->ai_w_jitter > 0) {
      snprintf(nm, sizeof nm, "%.38s~", t[1]);
      add_arch(c, nm, c->ai_group, c->ai_w_jitter, K_JITTER, al, g->A, c->ai_sd, where);
    }
  } else if (is(t[0], "allin")) {
    if (nt != 1 + g->A) die("%s: expected 'allin' followed by one weight per asset (%d)", where, g->A);
    c->allin_group = group_or_die(c, c->allin_group, "allin", where);
    for (int a = 0; a < g->A; a++) {
      const double wt = parse_double(t[1 + a], where, "weight");
      if (wt <= 0) continue;
      int al[MAXA] = {0};
      al[a] = g->coins;
      snprintf(nm, sizeof nm, "allin_%.30s", g->asset[a]);
      add_arch(c, nm, c->allin_group, wt, K_EXACT, al, g->A, 0, where);
    }
  } else if (is(t[0], "arch")) {
    if (nt < 6 || nt > 7)
      die("%s: expected 'arch <name> <group> <weight> <kind> <allocation|-> [param]'", where);
    const int grp = find_group(c, t[2]);
    if (grp < 0) die("%s: unknown group '%s'", where, t[2]);
    const double wt = parse_double(t[3], where, "weight");
    int kind = -1;
    for (int k = 0; k < 4; k++)
      if (is(t[4], KIND_NAME[k])) kind = k;
    if (kind < 0) die("%s: kind must be exact, jitter, dirich or random", where);
    int al[MAXA] = {0};
    if (kind != K_RANDOM || strcmp(t[5], "-")) need_alloc(g, t[5], al, where);
    double param = kind == K_JITTER ? 5.0 : kind == K_DIRICH ? 20.0 : 1.0;
    if (nt == 7) param = parse_double(t[6], where, "param");
    if (param < 0 || (kind != K_JITTER && kind != K_EXACT && param <= 0))
      die("%s: param must be positive", where);
    add_arch(c, t[1], grp, wt, kind, al, g->A, param, where);
  } else {
    die("%s: unknown [crowd] key '%s'", where, t[0]);
  }
}

static void parse_observed_line(Config *cf, char **t, int nt, const char *where) {
  Observed *o = &cf->o;
  const Game *g = &cf->g;
  if (g->A == 0) die("%s: [game] must come before [observed]", where);
  if (is(t[0], "players") && nt == 2) {
    o->n = (int)parse_long(t[1], 2, 10000000, where, "players");
  } else if (is(t[0], "share")) {
    if (nt != 1 + g->A) die("%s: expected one share (in %%) per asset", where);
    for (int a = 0; a < g->A; a++) {
      const int nd = parse_fixed(t[1 + a], 2, &o->share_bp[a]);
      if (nd < 0) die("%s: bad share '%s'", where, t[1 + a]);
      o->share_half[a] = 50.0 * pow(10.0, -nd); /* 21.4 -> +-0.05% = 5 bp */
    }
    o->have_share = 1;
  } else if (is(t[0], "average")) {
    if (nt != 1 + g->A) die("%s: expected one average per asset", where);
    for (int a = 0; a < g->A; a++) o->avg[a] = parse_double(t[1 + a], where, "average");
    o->have_avg = 1;
  } else if (is(t[0], "count")) {
    if (nt != 3) die("%s: expected 'count <allocation> <players>'", where);
    if (o->ncount >= MAXCOUNT) die("%s: at most %d count lines", where, MAXCOUNT);
    need_alloc(g, t[1], o->count_alloc[o->ncount], where);
    o->count_n[o->ncount] = (int)parse_long(t[2], 0, 10000000, where, "count");
    o->ncount++;
  } else if (is(t[0], "others_max") && nt == 2) {
    o->others_max = (int)parse_long(t[1], 0, 10000000, where, "others_max");
  } else if (is(t[0], "myplan") && nt == 2) {
    need_alloc(g, t[1], o->my, where);
    o->have_my = 1;
  } else if (is(t[0], "myvalue") && nt == 2) {
    o->myvalue = parse_double(t[1], where, "myvalue");
    o->have_myvalue = 1;
  } else if (is(t[0], "myrank") && nt == 2) {
    o->myrank = (int)parse_long(t[1], 1, 10000000, where, "myrank");
  } else if (is(t[0], "myscore") && nt == 2) {
    o->myscore = parse_double(t[1], where, "myscore");
    o->myscore_half = 0.5 * pow(10.0, -decimals_of(t[1]));
  } else if (is(t[0], "best")) {
    if (nt != 4) die("%s: expected 'best <allocation> <value> <players>'", where);
    need_alloc(g, t[1], o->best, where);
    o->bestvalue = parse_double(t[2], where, "best value");
    o->bestcount = (int)parse_long(t[3], 0, 10000000, where, "players");
    o->have_best = 1;
  } else {
    die("%s: unknown [observed] key '%s' (or wrong number of values)", where, t[0]);
  }
}

static void config_finish(Config *cf) {
  Game *g = &cf->g;
  Crowd *c = &cf->c;
  Observed *o = &cf->o;
  const char *src = cf->source;
  if (g->A < 2) die("%s: [game] needs at least two 'asset' lines", src);
  if (g->n < 2) {
    if (o->n >= 2)
      g->n = o->n;
    else
      die("%s: set 'players <n>' in [game]", src);
  }
  if (pow(g->coins + 1.0, g->A) > 9.0e18) die("%s: too many coins/assets to encode", src);
  if (c->G == 0 || c->NA == 0) die("%s: [crowd] needs 'group' lines and archetypes", src);
  double gs = 0;
  for (int k = 0; k < c->G; k++) gs += c->gmean[k];
  if (gs <= 0) die("%s: group shares must add up to something positive", src);
  for (int k = 0; k < c->G; k++) {
    int members = 0;
    for (int j = 0; j < c->NA; j++) members += c->arch[j].group == k && c->arch[j].weight > 0;
    if (c->gmean[k] > 0 && !members) die("%s: group '%s' has a share but no archetype", src, c->gname[k]);
  }
  game_finish(g);
  crowd_finish(c, g->A, g->coins);
  for (int j = 0; j < o->ncount; j++) o->count_code[j] = alloc_code(o->count_alloc[j], g->A, g->coins);
  if (o->have && o->n == 0) o->n = g->n;
}

static void config_parse(Config *cf, const char *text, const char *source) {
  memset(cf, 0, sizeof *cf);
  Game *g = &cf->g;
  Crowd *c = &cf->c;
  g->coins = 100;
  g->scoring = SC_RANK;
  c->conc_groups = 40;
  c->conc_within = 20;
  c->ai_w_exact = 1;
  c->ai_w_jitter = 3;
  c->ai_sd = 6;
  c->ai_group = c->allin_group = -1;
  cf->o.others_max = -1;
  cf->o.myscore_half = 0.05;
  snprintf(cf->source, sizeof cf->source, "%s", source);
  int section = 0, lineno = 0;
  const char *p = text;
  while (*p) {
    const char *eol = strchr(p, '\n');
    const size_t len = eol ? (size_t)(eol - p) : strlen(p);
    char raw[1024], line[2600], where[260], *tok[MAXTOK];
    lineno++;
    if (len >= sizeof raw) die("%s:%d: line too long", source, lineno);
    memcpy(raw, p, len);
    raw[len] = 0;
    p = eol ? eol + 1 : p + len;
    char *hash = strchr(raw, '#');
    if (hash) *hash = 0;
    space_ops(raw, line, sizeof line);
    const int nt = tokenize(line, tok);
    snprintf(where, sizeof where, "%s:%d", source, lineno);
    if (nt < 0) die("%s: too many words on one line", where);
    if (nt == 0) continue;
    if (tok[0][0] == '[') {
      if (is(tok[0], "[game]"))
        section = 1;
      else if (is(tok[0], "[crowd]"))
        section = 2;
      else if (is(tok[0], "[observed]"))
        section = 3, cf->o.have = 1;
      else
        die("%s: unknown section %s", where, tok[0]);
      continue;
    }
    if (section == 1)
      parse_game_line(cf, tok, nt, where);
    else if (section == 2)
      parse_crowd_line(cf, tok, nt, where);
    else if (section == 3)
      parse_observed_line(cf, tok, nt, where);
    else
      die("%s: put this line under [game], [crowd] or [observed]", where);
  }
  config_finish(cf);
}

static char *builtin_text(void) {
  size_t len = 1;
  for (int i = 0; DAY6_CONFIG[i]; i++) len += strlen(DAY6_CONFIG[i]) + 1;
  char *s = xmalloc(len);
  size_t k = 0;
  for (int i = 0; DAY6_CONFIG[i]; i++) {
    const size_t L = strlen(DAY6_CONFIG[i]);
    memcpy(s + k, DAY6_CONFIG[i], L);
    k += L;
    s[k++] = '\n';
  }
  s[k] = 0;
  return s;
}

static char *read_file(const char *path) {
  FILE *f = fopen(path, "rb");
  if (!f) die("cannot open '%s'", path);
  size_t cap = 1 << 16, len = 0;
  char *buf = xmalloc(cap);
  for (;;) {
    const size_t got = fread(buf + len, 1, cap - len - 1, f);
    len += got;
    if (got == 0) break;
    if (len + 1 >= cap) buf = xrealloc(buf, cap *= 2);
  }
  fclose(f);
  buf[len] = 0;
  return buf;
}

static void config_load(Config *cf, const char *path) {
  char *text = path ? read_file(path) : builtin_text();
  config_parse(cf, text, path ? path : "built-in Day 6 config");
  free(text);
}

/* ================================================================= 6 ROOMS
 * A simulated room = n players: n-1 OTHERS drawn from the crowd, plus YOUR
 * seat. To evaluate millions of portfolios against the same rooms (common
 * random numbers) we precompute, per room, everything that does not depend
 * on you:
 *   tot[a]     coins the others put in asset a.
 *   Your 100 coins can still flip a cliff only if the others are within 100
 *   coins of it. For every cliff we find the smallest k such that "your
 *   coins in that asset >= k" crosses it. If k == 0 it is crossed whatever
 *   you do (base_mask); if k > coins it never is; otherwise it is SWITCHABLE.
 *   For every combination of switchable cliffs (2^ns blocks, usually 1 or 2)
 *   we store the others' final values, sorted, plus an optional rank table.
 * Scoring a portfolio in a room is then: pick the block, compute your value,
 * look up how many others are below / equal. */

typedef struct {
  int64_t tot[MAXA];  /* coins the n-1 OTHER players put in each asset        */
  int64_t full[MAXA]; /* ... plus one more crowd player in your seat          */
  unsigned base_mask; /* cliffs crossed whatever you play                     */
  unsigned full_mask; /* regime of the all-crowd room (used for forecasts)    */
  int ns;             /* cliffs your coins could still flip (usually 0 or 1)  */
  int sw_cliff[MAXF]; /* switchable cliff j is crossed iff your coins in      */
  int sw_k[MAXF];     /*   its asset are >= sw_k[j]                           */
  int64_t *vals;      /* 2^ns blocks of m sorted values (others' final values) */
  uint16_t *tab;      /* optional, per block: for every possible value v,     */
                      /*   (#others below v, #others not above v)             */
} Room;

typedef struct {
  int R, n, m; /* rooms, players per room, others per room (m = n - 1) */
  Room *room;
} RoomSet;

typedef struct { /* crowd mixes accepted by calibrate, reused as a crowd */
  int nvec, NA;
  double *w;
} Posterior;

static void draw_weights(const Crowd *c, const Posterior *post, Rng *r, double *w) {
  if (post && post->nvec > 0) {
    long k = (long)(rng_unif(r) * post->nvec);
    if (k >= post->nvec) k = post->nvec - 1;
    memcpy(w, post->w + (size_t)k * (size_t)post->NA, sizeof(double) * (size_t)post->NA);
  } else {
    crowd_draw_weights(c, r, w);
  }
}

/* n players: pick an archetype by weight (binary search on the cumulative
 * weights), then draw that archetype's allocation. */
static void draw_players(const Crowd *c, int A, int coins, const double *w, int n, Rng *r, int *alloc,
                         int *arch_of) {
  double cum[MAXARCH], s = 0.0;
  for (int k = 0; k < c->NA; k++) cum[k] = (s += w[k]);
  for (int i = 0; i < n; i++) {
    const double u = rng_unif(r) * s;
    int lo = 0, hi = c->NA - 1;
    while (lo < hi) {
      const int mid = (lo + hi) / 2;
      if (u < cum[mid])
        hi = mid;
      else
        lo = mid + 1;
    }
    arch_draw(&c->arch[lo], A, coins, r, alloc + (size_t)i * (size_t)A);
    if (arch_of) arch_of[i] = lo;
  }
}

static unsigned block_mask(const Room *rm, int b) {
  unsigned mask = rm->base_mask;
  for (int j = 0; j < rm->ns; j++)
    if ((b >> j) & 1) mask |= 1u << rm->sw_cliff[j];
  return mask;
}

/* Which block (and so which regime) applies if YOU play p in this room. */
static inline int room_block(const Room *rm, const Game *g, const int *p, unsigned *mask) {
  unsigned msk = rm->base_mask;
  int b = 0;
  for (int j = 0; j < rm->ns; j++)
    if (p[g->cliff[rm->sw_cliff[j]].asset] >= rm->sw_k[j]) {
      b |= 1 << j;
      msk |= 1u << rm->sw_cliff[j];
    }
  *mask = msk;
  return b;
}

/* alloc holds n players: 0..n-2 are the others, n-1 is a crowd player in your
 * seat (only used for the all-crowd forecast numbers). */
static void room_finish(Room *rm, const Game *g, int n, const int *alloc) {
  const int A = g->A, m = n - 1;
  const int64_t RT = (int64_t)n * g->coins; /* everyone invests every coin */
  memset(rm, 0, sizeof *rm);
  for (int i = 0; i < m; i++)
    for (int a = 0; a < A; a++) rm->tot[a] += alloc[(size_t)i * A + a];
  for (int a = 0; a < A; a++) rm->full[a] = rm->tot[a] + alloc[(size_t)m * A + a];
  rm->full_mask = regime_of(g, rm->full, RT);
  for (int f = 0; f < g->F; f++) {
    const Cliff *c = &g->cliff[f];
    int k = 0;
    while (k <= g->coins && !cliff_on(c, rm->tot[c->asset] + k, RT)) k++;
    if (k == 0)
      rm->base_mask |= 1u << f;
    else if (k <= g->coins) {
      rm->sw_cliff[rm->ns] = f;
      rm->sw_k[rm->ns] = k;
      rm->ns++;
    }
  }
  const int nb = 1 << rm->ns;
  rm->vals = xmalloc(sizeof(int64_t) * (size_t)nb * (size_t)m);
  rm->tab = (g->vtab && m < 65535) ? xmalloc(sizeof(uint16_t) * 2 * (size_t)nb * (size_t)g->vtab) : NULL;
  for (int b = 0; b < nb; b++) {
    const unsigned mask = block_mask(rm, b);
    int64_t *v = rm->vals + (size_t)b * m;
    for (int i = 0; i < m; i++) v[i] = value_of(g, alloc + (size_t)i * A, mask);
    qsort(v, (size_t)m, sizeof *v, cmp_i64);
    if (rm->tab) { /* one merge pass over the sorted values */
      uint16_t *t = rm->tab + (size_t)b * 2 * (size_t)g->vtab;
      int lo = 0, hi = 0;
      for (int j = 0; j < g->vtab; j++) {
        const int64_t val = (int64_t)j * g->vstep;
        while (lo < m && v[lo] < val) lo++;
        while (hi < m && v[hi] <= val) hi++;
        t[2 * j] = (uint16_t)lo;
        t[2 * j + 1] = (uint16_t)hi;
      }
    }
  }
}

static RoomSet roomset_build(const Config *cf, const Posterior *post, int R, int n, uint64_t seed,
                             int stream) {
  RoomSet rs;
  rs.R = R;
  rs.n = n;
  rs.m = n - 1;
  rs.room = xcalloc((size_t)R, sizeof(Room));
  const int A = cf->g.A;
  OMP(omp parallel) {
    int *alloc = xmalloc(sizeof(int) * (size_t)n * (size_t)A);
    double *w = xmalloc(sizeof(double) * (size_t)cf->c.NA);
    OMP(omp for schedule(dynamic, 4))
    for (int r = 0; r < R; r++) {
      Rng rng;
      rng_init(&rng, seed, (uint64_t)stream, (uint64_t)r);
      draw_weights(&cf->c, post, &rng, w);
      draw_players(&cf->c, A, cf->g.coins, w, n, &rng, alloc, NULL);
      room_finish(&rs.room[r], &cf->g, n, alloc);
    }
    free(alloc);
    free(w);
  }
  return rs;
}

static void roomset_free(RoomSet *rs) {
  for (int r = 0; r < rs->R; r++) {
    free(rs->room[r].vals);
    free(rs->room[r].tab);
  }
  free(rs->room);
  rs->room = NULL;
}

/* =============================================================== 7 SCORING
 * Rank score = 100 x (players you beat + 0.5 x players you tie) / (n - 1).
 * With the others' values sorted, "players you beat" is a lower bound and
 * "beat + tie" an upper bound: two binary searches (or one table lookup). */

typedef struct {
  int lo, hi; /* others strictly below you, others not above you */
} LoHi;

static inline int lower_bound_i64(const int64_t *a, int n, int64_t v) {
  int lo = 0;
  while (n > 0) {
    const int half = n >> 1;
    if (a[lo + half] < v)
      lo += half + 1, n -= half + 1;
    else
      n = half;
  }
  return lo;
}

static inline int upper_bound_i64(const int64_t *a, int n, int64_t v) {
  int lo = 0;
  while (n > 0) {
    const int half = n >> 1;
    if (a[lo + half] <= v)
      lo += half + 1, n -= half + 1;
    else
      n = half;
  }
  return lo;
}

static inline LoHi room_lohi(const Room *rm, const Game *g, int m, int b, int64_t v) {
  LoHi r;
  if (rm->tab) {
    const uint16_t *t = rm->tab + 2 * ((size_t)b * (size_t)g->vtab + (size_t)(v / g->vstep));
    r.lo = t[0];
    r.hi = t[1];
  } else {
    const int64_t *a = rm->vals + (size_t)b * m;
    r.lo = lower_bound_i64(a, m, v);
    r.hi = upper_bound_i64(a, m, v);
  }
  return r;
}

/* k-th value of the m others with you inserted at position pos */
static double merged_at(const int64_t *a, int64_t v, int pos, int k) {
  return (double)(k < pos ? a[k] : k == pos ? v : a[k - 1]);
}

static double score_from(int scoring, const Room *rm, int m, int b, int64_t v, LoHi lh) {
  if (scoring == SC_RANK) return 100.0 * (lh.lo + 0.5 * (lh.hi - lh.lo)) / m;
  if (scoring == SC_VALUE) return (double)v / MSCALE;
  /* relative: worst value -> 0, median -> 50, best -> 100, linear between */
  const int64_t *a = rm->vals + (size_t)b * m;
  const int N = m + 1;
  const double best = (double)(a[m - 1] > v ? a[m - 1] : v);
  const double worst = (double)(a[0] < v ? a[0] : v);
  const double med = (N & 1) ? merged_at(a, v, lh.lo, N / 2)
                             : 0.5 * (merged_at(a, v, lh.lo, N / 2 - 1) + merged_at(a, v, lh.lo, N / 2));
  if ((double)v >= med) return best > med ? 50.0 + 50.0 * ((double)v - med) / (best - med) : 100.0;
  return 50.0 * ((double)v - worst) / (med - worst);
}

/* k-th smallest of x[0..n) (0-based); reorders x. Three-way partition so the
 * many exact ties in rank scores cannot make it quadratic. */
static double select_kth(double *x, int n, int k) {
  int lo = 0, hi = n - 1;
  while (lo < hi) {
    const double a = x[lo], b = x[lo + (hi - lo) / 2], c = x[hi];
    const double piv = a < b ? (b < c ? b : (a < c ? c : a)) : (a < c ? a : (b < c ? c : b));
    int lt = lo, i = lo, gt = hi;
    while (i <= gt) {
      if (x[i] < piv) {
        const double t = x[lt];
        x[lt++] = x[i];
        x[i++] = t;
      } else if (x[i] > piv) {
        const double t = x[gt];
        x[gt--] = x[i];
        x[i] = t;
      } else {
        i++;
      }
    }
    if (k < lt)
      hi = lt - 1;
    else if (k > gt)
      lo = gt + 1;
    else
      return piv;
  }
  return x[lo];
}

static int qindex(int n, double q) { /* nearest-rank quantile index */
  int k = (int)ceil(q * n) - 1;
  return k < 0 ? 0 : k >= n ? n - 1 : k;
}

static double quantile(const double *x, int n, double q, double *tmp) {
  memcpy(tmp, x, sizeof(double) * (size_t)n);
  return select_kth(tmp, n, qindex(n, q));
}

typedef struct {
  double mean, se, p10, p50, p90, ptop10, pge90;
} PStat;

/* Score portfolio p in every room of rs. scratch holds rs->R doubles.
 * full = 0: only mean and p10 (the optimiser's inner loop).
 * full = 1: everything; reg_sum/reg_n (size 2^F, may be NULL) collect the
 * score by regime, where the regime includes YOUR coins. */
static void eval_portfolio(const RoomSet *rs, const Game *g, int scoring, const int *p, int full,
                           double *scratch, PStat *st, double *reg_sum, long *reg_n) {
  const int m = rs->m, n = rs->n, R = rs->R;
  double s = 0.0, s2 = 0.0;
  long top = 0, ge = 0;
  for (int r = 0; r < R; r++) {
    const Room *rm = &rs->room[r];
    unsigned mask;
    const int b = room_block(rm, g, p, &mask);
    const int64_t v = value_of(g, p, mask);
    const LoHi lh = room_lohi(rm, g, m, b, v);
    const double sc = score_from(scoring, rm, m, b, v, lh);
    scratch[r] = sc;
    s += sc;
    s2 += sc * sc;
    if (full) {
      if (10L * (m - lh.hi + 1) <= n) top++; /* rank = 1 + players above you */
      if (scoring == SC_RANK ? 10L * lh.lo + 5L * (lh.hi - lh.lo) >= 9L * m : sc >= 90.0) ge++;
      if (reg_sum) {
        reg_sum[mask] += sc;
        reg_n[mask]++;
      }
    }
  }
  st->mean = s / R;
  const double var = R > 1 ? (s2 - s * s / R) / (R - 1) : 0.0;
  st->se = sqrt(var > 0 ? var / R : 0.0);
  st->p10 = select_kth(scratch, R, qindex(R, 0.10));
  if (full) {
    st->p50 = select_kth(scratch, R, qindex(R, 0.50));
    st->p90 = select_kth(scratch, R, qindex(R, 0.90));
    st->ptop10 = (double)top / R;
    st->pge90 = (double)ge / R;
  } else {
    st->p50 = st->p90 = st->ptop10 = st->pge90 = 0.0;
  }
}

/* Your score in room r if you play p (the regime includes your coins). */
static double score_in_room(const RoomSet *rs, const Game *g, int r, const int *p, int64_t *value) {
  const Room *rm = &rs->room[r];
  unsigned mask;
  const int b = room_block(rm, g, p, &mask);
  const int64_t v = value_of(g, p, mask);
  if (value) *value = v;
  return score_from(g->scoring, rm, rs->m, b, v, room_lohi(rm, g, rs->m, b, v));
}

/* Mean of (score of p - score of q) over the rooms, with its PAIRED standard
 * error. Both portfolios face the same rooms, so most of the room-to-room
 * noise cancels and small differences can be told apart. */
static void paired_diff(const RoomSet *rs, const Game *g, const int *p, const int *q, double *mean,
                        double *se) {
  double s = 0.0, s2 = 0.0;
  for (int r = 0; r < rs->R; r++) {
    const double d = score_in_room(rs, g, r, p, NULL) - score_in_room(rs, g, r, q, NULL);
    s += d;
    s2 += d * d;
  }
  const int R = rs->R;
  *mean = s / R;
  const double var = R > 1 ? (s2 - s * s / R) / (R - 1) : 0.0;
  *se = sqrt(var > 0 ? var / R : 0.0);
}

/* ============================================================= 8 REPORTING */

static char *alloc_str(const int *p, int A, char *buf, size_t sz) {
  size_t k = 0;
  buf[0] = 0;
  for (int a = 0; a < A && k < sz; a++) {
    const int w = snprintf(buf + k, sz - k, "%s%d", a ? "/" : "", p[a]);
    if (w < 0) break;
    k += (size_t)w;
  }
  return buf;
}

static char *mult_str(const Game *g, unsigned mask, char *buf, size_t sz) {
  size_t k = 0;
  buf[0] = 0;
  for (int a = 0; a < g->A && k < sz; a++) {
    const int w = snprintf(buf + k, sz - k, "%s%g", a ? "/" : "", (double)g->mult[mask][a] / MSCALE);
    if (w < 0) break;
    k += (size_t)w;
  }
  return buf;
}

static char *regime_str(const Game *g, unsigned mask, char *buf, size_t sz) {
  size_t k = 0;
  buf[0] = 0;
  for (int f = 0; f < g->F; f++) {
    if (!((mask >> f) & 1u)) continue;
    const int w = snprintf(buf + k, sz - k, "%s%s", k ? "+" : "", g->cliff[f].label);
    if (w < 0 || (size_t)w >= sz - k) break;
    k += (size_t)w;
  }
  if (k == 0) snprintf(buf, sz, "no cliff crossed");
  return buf;
}

static char *cliff_def(const Game *g, int f, char *buf, size_t sz) {
  char pb[24];
  pct_str(g->cliff[f].bp, pb, sizeof pb);
  snprintf(buf, sz, "%s %s %s", g->asset[g->cliff[f].asset], g->cliff[f].strict ? ">" : ">=", pb);
  return buf;
}

static void print_asset_order(const Game *g) {
  printf("(allocations and multipliers are listed as ");
  for (int a = 0; a < g->A; a++) printf("%s%s", a ? "/" : "", g->asset[a]);
  printf(")\n");
}

static void print_prob(const char *what, long cnt, long R) {
  const double p = (double)cnt / R;
  if (cnt == 0)
    printf("%s = 0       (none in %ld rooms: below %.4f at 95%%)\n", what, R, 3.0 / R);
  else if (cnt == R)
    printf("%s = 1       (every one of %ld rooms)\n", what, R);
  else
    printf("%s = %.3f   (se %.3f)\n", what, p, sqrt(p * (1 - p) / R));
}

/* The regime of the observed room. Published shares are rounded (20.6%
 * means 20.55%-20.65%), so a cliff is only certain when the whole rounding
 * interval lies on one side of it; otherwise it is flagged ambiguous. */
static unsigned observed_mask(const Config *cf, unsigned *ambiguous) {
  const Game *g = &cf->g;
  const Observed *o = &cf->o;
  unsigned mask = 0, amb = 0;
  for (int f = 0; f < g->F; f++) {
    const Cliff *c = &g->cliff[f];
    const double s = (double)o->share_bp[c->asset], h = o->share_half[c->asset];
    const double t = (double)c->bp;
    const int mid = c->strict ? s > t : s >= t;
    const int lo = c->strict ? s - h > t : s - h >= t;
    const int hi = c->strict ? s + h > t : s + h >= t;
    if (mid) mask |= 1u << f;
    if (lo != hi) amb |= 1u << f;
  }
  if (ambiguous) *ambiguous = amb;
  return mask;
}

/* Sort regime masks by count, most common first. */
static int order_regimes(const long *cnt, int NM, int *order) {
  int k = 0;
  for (int m = 0; m < NM; m++) {
    if (!cnt[m]) continue;
    int pos = k++;
    while (pos > 0 && cnt[order[pos - 1]] < cnt[m]) {
      order[pos] = order[pos - 1];
      pos--;
    }
    order[pos] = m;
  }
  return k;
}

/* Reallocation check. For each asset you hold (>= 5 coins), move ALL of it
 * into each other asset and re-score every room. Your coins are part of the
 * room, so a move that tips a cliff (e.g. pushes Toy over 25%) counts with its
 * real effect. Warn when some move
 *   - does better in >= 90% of rooms ("better" = a higher score, or the same
 *     score with a higher value), AND
 *   - raises your average score: a move that wins a little in 95% of rooms but
 *     loses a lot in the other 5% is not a mistake to fix.
 * Day 6: with P(melt and Insurance > 15%) = 0.95, moving 53 Candy (1.5x) into
 * Insurance (2x after a melt) does better in 95% of rooms and on average.
 * Returns the number of warnings. */
static int consistency_check(const RoomSet *rs, const Game *g, const int *p, int verbose) {
  int warns = 0;
  for (int i = 0; i < g->A; i++) {
    if (p[i] < 5) continue;
    int bj = -1;
    long bup = 0, bdown = 0;
    double bavg = 0.0;
    for (int j = 0; j < g->A; j++) {
      if (j == i) continue;
      int q[MAXA];
      memcpy(q, p, sizeof(int) * (size_t)g->A);
      q[j] += q[i];
      q[i] = 0;
      long up = 0, down = 0;
      double sum = 0.0;
      for (int r = 0; r < rs->R; r++) {
        int64_t v1, v2;
        const double s1 = score_in_room(rs, g, r, p, &v1), s2 = score_in_room(rs, g, r, q, &v2);
        sum += s2 - s1;
        if (s2 > s1 || (s2 == s1 && v2 > v1))
          up++;
        else if (s2 < s1 || v2 < v1)
          down++;
      }
      if (sum > 0 && up > bup) bup = up, bdown = down, bavg = sum / rs->R, bj = j;
    }
    if (bj >= 0 && 10 * bup >= 9L * rs->R) {
      warns++;
      if (verbose)
        printf(
            "  WARNING: moving your %d %s coins into %s does better in %.0f%% of rooms, worse in %.0f%%,\n"
            "           and changes your average score by %+.1f (cliffs the move itself crosses included).\n"
            "           Unless it is a deliberate hedge, move them.\n",
            p[i], g->asset[i], g->asset[bj], 100.0 * bup / rs->R, 100.0 * bdown / rs->R, bavg);
    }
  }
  if (verbose && !warns)
    printf(
        "  ok: no move of a whole holding into another asset does better in 90%%+ of rooms AND on average\n");
  return warns;
}

/* Which regimes a portfolio is built for: where its average score beats its
 * own overall average. */
static void built_for(const Game *g, const int *p, const double *reg_sum, const long *reg_n, long R,
                      double mean) {
  const int NM = 1 << g->F;
  int *order = xmalloc(sizeof(int) * (size_t)NM);
  const int k = order_regimes(reg_n, NM, order);
  char b1[160], b2[64];
  double pfor = 0.0;
  printf("  %-34s %6s %8s %9s\n", "regime (with your coins in the room)", "P", "value", "E[score]");
  for (int i = 0; i < k; i++) {
    const int m = order[i];
    const double pm = (double)reg_n[m] / R, e = reg_sum[m] / reg_n[m];
    if (pm < 0.005) continue;
    const int good = e >= mean;
    if (good) pfor += pm;
    printf("  %-34.34s %6.3f %8.1f %9.1f   %s  [pays %s]\n", regime_str(g, (unsigned)m, b1, sizeof b1), pm,
           (double)value_of(g, p, (unsigned)m) / MSCALE, e, good ? "built for" : "weak     ",
           mult_str(g, (unsigned)m, b2, sizeof b2));
  }
  printf("  -> built for regimes with total probability %.2f\n", pfor);
  free(order);
}

/* A cliff is a COIN FLIP when it is crossed in 20-80% of rooms. Being near the
 * threshold is not enough: a crowd that sits at 26% against a 25% cliff in
 * every room is near it, but the outcome is certain. */
static int is_coin_flip(double p_crossed) { return p_crossed >= 0.2 && p_crossed <= 0.8; }

/* Report every cliff that is a coin flip, or near its threshold but decided. */
static void report_coin_flips(const Config *cf, const RoomSet *rs) {
  const Game *g = &cf->g;
  const int R = rs->R;
  const int64_t RT = (int64_t)rs->n * g->coins;
  double *sh = xmalloc(sizeof(double) * (size_t)R);
  char b1[64];
  int any = 0;
  for (int f = 0; f < g->F; f++) {
    long on = 0;
    for (int r = 0; r < R; r++) {
      sh[r] = 100.0 * (double)rs->room[r].full[g->cliff[f].asset] / (double)RT;
      on += (rs->room[r].full_mask >> f) & 1u;
    }
    const double med = select_kth(sh, R, qindex(R, 0.5)), thr = (double)g->cliff[f].bp / 100.0,
                 pc = (double)on / R;
    if (is_coin_flip(pc) || fabs(med - thr) < 3.0) {
      any = 1;
      printf("  %-10s %-18s median share %5.1f%% vs %g%% (%+.1f pts), P(crossed) = %.2f  -> %s\n",
             g->cliff[f].label, cliff_def(g, f, b1, sizeof b1), med, thr, med - thr, pc,
             is_coin_flip(pc) ? "coin flip" : "near the cliff, but decided");
    }
  }
  if (!any) printf("  none: no cliff is crossed in 20-80%% of rooms or within 3 pts of its median share\n");
  free(sh);
}

static void print_crowd_prior(const Crowd *c, uint64_t seed) {
  const int D = 20000;
  double *gs = xmalloc(sizeof(double) * (size_t)D * (size_t)c->G);
  double *w = xmalloc(sizeof(double) * (size_t)c->NA), *tmp = xmalloc(sizeof(double) * D);
  for (int d = 0; d < D; d++) {
    Rng r;
    rng_init(&r, seed, STREAM_GROUPS, (uint64_t)d);
    crowd_draw_weights(c, &r, w);
    for (int g = 0; g < c->G; g++) gs[(size_t)g * D + d] = 0.0;
    for (int k = 0; k < c->NA; k++) gs[(size_t)c->arch[k].group * D + d] += w[k];
  }
  printf("Crowd prior: share of the room per group (varies from room to room; "
         "conc_groups %g, conc_within %g)\n",
         c->conc_groups, c->conc_within);
  printf("  %-10s %6s %6s %6s  %s\n", "group", "mean", "p5", "p95", "archetypes");
  for (int g = 0; g < c->G; g++) {
    double mean = 0.0;
    const double *x = gs + (size_t)g * D;
    for (int d = 0; d < D; d++) mean += x[d];
    printf("  %-10s %6.3f %6.3f %6.3f  %d\n", c->gname[g], mean / D, quantile(x, D, 0.05, tmp),
           quantile(x, D, 0.95, tmp), c->gsize[g]);
  }
  printf("\n");
  free(gs);
  free(w);
  free(tmp);
}

/* ================================================================= 9 MODES */

enum { M_REPLAY, M_PRIOR, M_CALIBRATE, M_OPTIMISE, M_SENSITIVITY, M_TEST };

typedef struct {
  int mode;
  const char *config, *save, *posterior;
  int rooms, val_rooms, n, step, top, centres, threads, scoring, abc_regime, dup_slack;
  int abc_dupes, abc_rank;
  long abc_draws;
  double abc_tol, abc_count_z, prescreen_z, allin_share, ai_share;
  uint64_t seed;
  int nport;
  const char *port_text[MAXPORT];
  int port[MAXPORT][MAXA];
} Opts;

typedef struct {
  char name[40];
  int p[MAXA];
} Named;

static int named_add(Named *list, int k, int max, const char *name, const int *p, int A) {
  if (k >= max) return k;
  for (int i = 0; i < k; i++)
    if (!memcmp(list[i].p, p, sizeof(int) * (size_t)A)) return k;
  memset(&list[k], 0, sizeof list[k]);
  snprintf(list[k].name, sizeof list[k].name, "%s", name);
  memcpy(list[k].p, p, sizeof(int) * (size_t)A);
  return k + 1;
}

/* Portfolios to report: --portfolio ones, else your plan, the ex-post best,
 * all-in corners, the equal split and every AI answer. */
static int reference_portfolios(const Config *cf, const Opts *op, Named *list, int max) {
  const Game *g = &cf->g;
  const Observed *o = &cf->o;
  const Crowd *c = &cf->c;
  char nm[48];
  int k = 0;
  if (op->nport > 0) {
    for (int i = 0; i < op->nport; i++) {
      snprintf(nm, sizeof nm, "portfolio %d", i + 1);
      k = named_add(list, k, max, nm, op->port[i], g->A);
    }
    return k;
  }
  if (o->have_my) k = named_add(list, k, max, "your plan", o->my, g->A);
  if (o->have_best) k = named_add(list, k, max, "ex-post best", o->best, g->A);
  for (int a = 0; a < g->A; a++) {
    int p[MAXA] = {0};
    p[a] = g->coins;
    snprintf(nm, sizeof nm, "all-in %.30s", g->asset[a]);
    k = named_add(list, k, max, nm, p, g->A);
  }
  if (g->coins % g->A == 0) {
    int p[MAXA];
    for (int a = 0; a < g->A; a++) p[a] = g->coins / g->A;
    k = named_add(list, k, max, "equal split", p, g->A);
  }
  for (int i = 0; i < c->NA; i++)
    if (c->arch[i].kind == K_EXACT && c->arch[i].group == c->ai_group)
      k = named_add(list, k, max, c->arch[i].name, c->arch[i].alloc, g->A);
  return k;
}

static void print_pstat_header(void) {
  printf("  %-16s %-15s %6s %5s %6s %6s %6s %7s %6s\n", "portfolio", "allocation", "mean", "se", "p10", "p50",
         "p90", "top10%", "P>=90");
}

static void print_pstat_row(const char *name, const int *p, int A, const PStat *s, int scoring) {
  char b[64];
  printf("  %-16.16s %-15s %6.1f %5.2f %6.1f %6.1f %6.1f %7.3f ", name, alloc_str(p, A, b, sizeof b), s->mean,
         s->se, s->p10, s->p50, s->p90, s->ptop10);
  if (scoring == SC_VALUE)
    printf("%6s\n", "-");
  else
    printf("%6.3f\n", s->pge90);
}

/* ---------------------------------------------------------------- replay */

/* Competition ranking: rank = 1 + players strictly above you. Try every
 * possible number of ties and keep those that reproduce the published score
 * after rounding. */
static int rank_ties(int n, int rank, double score, double half, int *ties, int maxsol) {
  int k = 0;
  const int above = rank - 1;
  for (int t = 0; above + t <= n - 1; t++) {
    const int below = n - 1 - above - t;
    const double s = 100.0 * (below + 0.5 * t) / (n - 1);
    if (fabs(s - score) <= half + 1e-9) {
      if (k < maxsol) ties[k] = t;
      k++;
    }
  }
  return k;
}

static int mode_replay(const Config *cf) {
  const Game *g = &cf->g;
  const Observed *o = &cf->o;
  if (!o->have_share) die("replay needs a 'share' line in [observed]");
  const int n = o->n > 0 ? o->n : g->n;
  char b1[160];
  unsigned amb;
  const unsigned mask = observed_mask(cf, &amb);
  int fails = 0;

  printf("REPLAY: %s\n", g->name);
  printf("%d players x %d coins = %lld coins in the room\n\n", n, g->coins, (long long)n * g->coins);
  printf("Room ownership as published, and the cliffs it decides\n");
  printf("  %-11s %6s   %-10s %-17s %s\n", "asset", "share", "cliff", "rule", "status");
  for (int a = 0; a < g->A; a++) {
    int any = 0;
    for (int f = 0; f < g->F; f++) {
      if (g->cliff[f].asset != a) continue;
      const double d = (double)(o->share_bp[a] - g->cliff[f].bp) / 100.0;
      if (any)
        printf("  %-11s %6s   ", "", "");
      else
        printf("  %-11s %5.1f%%   ", g->asset[a], (double)o->share_bp[a] / 100.0);
      printf("%-10s %-17s %s by %.1f pts%s\n", g->cliff[f].label, cliff_def(g, f, b1, sizeof b1),
             (mask >> f) & 1u ? "CROSSED" : "not crossed", fabs(d),
             (amb >> f) & 1u ? "  (too close to call after rounding!)" : "");
      any = 1;
    }
    if (!any) printf("  %-11s %5.1f%%   %-10s\n", g->asset[a], (double)o->share_bp[a] / 100.0, "-");
  }
  printf("\nRegime: %s\nMultipliers paid:", regime_str(g, mask, b1, sizeof b1));
  int64_t vmax = 0;
  for (int a = 0; a < g->A; a++) {
    printf(" %s %gx%s", g->asset[a], (double)g->mult[mask][a] / MSCALE, a + 1 < g->A ? "," : "\n");
    if (g->mult[mask][a] * g->coins > vmax) vmax = g->mult[mask][a] * g->coins;
  }

  Named rows[MAXPORT];
  int nr = 0;
  if (o->have_my) nr = named_add(rows, nr, MAXPORT, "your plan", o->my, g->A);
  if (o->have_best) nr = named_add(rows, nr, MAXPORT, "best plan", o->best, g->A);
  for (int j = 0; j < o->ncount; j++) {
    snprintf(b1, sizeof b1, "common (%d)", o->count_n[j]);
    nr = named_add(rows, nr, MAXPORT, b1, o->count_alloc[j], g->A);
  }
  for (int i = 0; i < cf->c.NA; i++)
    if (cf->c.arch[i].kind == K_EXACT && cf->c.arch[i].group == cf->c.ai_group)
      nr = named_add(rows, nr, MAXPORT, cf->c.arch[i].name, cf->c.arch[i].alloc, g->A);
  printf("\nFinal value in this regime (sum of coins x multiplier)\n");
  printf("  %-16s %-15s %8s %8s\n", "plan", "allocation", "value", "of best");
  for (int i = 0; i < nr; i++) {
    const int64_t v = value_of(g, rows[i].p, mask);
    printf("  %-16s %-15s %8.1f %7.0f%%\n", rows[i].name, alloc_str(rows[i].p, g->A, b1, sizeof b1),
           (double)v / MSCALE, vmax ? 100.0 * (double)v / (double)vmax : 0.0);
  }

  printf("\nChecks\n");
  if (o->have_my && o->have_myvalue) {
    const int64_t v = value_of(g, o->my, mask);
    const int ok = v == llround(o->myvalue * MSCALE);
    fails += !ok;
    printf("  [%s] your plan %s = %.1f coins (published %g)\n", ok ? "ok" : "FAIL",
           alloc_str(o->my, g->A, b1, sizeof b1), (double)v / MSCALE, o->myvalue);
  }
  if (o->have_best) {
    const int64_t v = value_of(g, o->best, mask);
    const int ok = v == llround(o->bestvalue * MSCALE);
    fails += !ok;
    printf("  [%s] best plan %s = %.1f coins (published %g, sent by %d players)\n", ok ? "ok" : "FAIL",
           alloc_str(o->best, g->A, b1, sizeof b1), (double)v / MSCALE, o->bestvalue, o->bestcount);
    /* information only: the published best is the best SUBMITTED plan, and an
     * unsubmitted plan could have paid more */
    printf("  [info] the most any plan could make in this regime is %.1f%s\n", (double)vmax / MSCALE,
           v == vmax ? " -- the best plan reached it" : " -- nobody submitted that plan");
  }
  if (o->have_avg) {
    int ok = 1;
    for (int a = 0; a < g->A; a++)
      if (fabs(100.0 * o->avg[a] / g->coins - (double)o->share_bp[a] / 100.0) >
          50.0 / g->coins + o->share_half[a] / 100.0) /* average in coins -> % of coins */
        ok = 0;
    fails += !ok;
    printf("  [%s] average allocation ", ok ? "ok" : "FAIL");
    for (int a = 0; a < g->A; a++) printf("%s%g", a ? "/" : "", o->avg[a]);
    printf(" matches the published shares (everyone invests all %d coins)\n", g->coins);
  }
  if (amb) printf("  [!!] a cliff is too close to call from rounded shares; regime may be wrong\n");
  if (o->myrank > 0 && o->myscore > 0) {
    int ties[8];
    const int k = rank_ties(n, o->myrank, o->myscore, o->myscore_half, ties, 8);
    printf("\nYour rank %d of %d with %.1f points decodes as (rank = 1 + players above you):\n", o->myrank, n,
           o->myscore);
    if (k == 0) printf("  no tie count reproduces that score: the site must rank ties differently\n");
    for (int i = 0; i < k && i < 8; i++)
      printf("  %d players above you, %d tied with you at your value, %d below\n", o->myrank - 1, ties[i],
             n - o->myrank - ties[i]);
  }
  printf("\n%s\n", fails ? "REPLAY: SOME CHECKS FAILED" : "REPLAY: all checks passed");
  return fails ? 1 : 0;
}

/* ----------------------------------------------------------------- prior */

static int mode_prior(const Config *cf, const Opts *op, const Posterior *post) {
  const Game *g = &cf->g;
  const Observed *o = &cf->o;
  const int R = op->rooms > 0 ? op->rooms : 4000, n = g->n, NM = 1 << g->F;
  const int64_t RT = (int64_t)n * g->coins;
  char b1[200], b2[200];
  printf("PRIOR: what to expect BEFORE the reveal (not calibrated to the answer)\n");
  printf("%d simulated rooms of n = %d players (%d others + you)\n", R, n, n - 1);
  print_asset_order(g);
  printf("\n");
  if (post)
    printf("crowd: %d accepted weight vectors from calibrate -- NOT a before-the-reveal view\n\n",
           post->nvec);
  else
    print_crowd_prior(&cf->c, op->seed);
  RoomSet rs = roomset_build(cf, post, R, n, op->seed, STREAM_PRIOR);

  printf("Cliff probabilities (a room of n crowd players)\n");
  for (int f = 0; f < g->F; f++) {
    long cnt = 0;
    for (int r = 0; r < R; r++) cnt += (rs.room[r].full_mask >> f) & 1u;
    snprintf(b2, sizeof b2, "  P(%-9s %-17s)", g->cliff[f].label, cliff_def(g, f, b1, sizeof b1));
    print_prob(b2, cnt, R);
  }

  long *rc = xcalloc((size_t)NM, sizeof(long));
  int *order = xmalloc(sizeof(int) * (size_t)NM);
  for (int r = 0; r < R; r++) rc[rs.room[r].full_mask]++;
  const int nreg = order_regimes(rc, NM, order);
  printf("\nJoint probability of every regime that occurred\n");
  printf("  %-36s %-18s %7s %7s %7s\n", "regime", "multipliers", "P", "se", "rooms");
  for (int i = 0; i < nreg; i++) {
    const double p = (double)rc[order[i]] / R;
    printf("  %-36.36s %-18s %7.3f %7.3f %7ld\n", regime_str(g, (unsigned)order[i], b1, sizeof b1),
           mult_str(g, (unsigned)order[i], b2, sizeof b2), p, sqrt(p * (1 - p) / R), rc[order[i]]);
  }
  if (NM > nreg) printf("  (the other %d regimes never occurred in %d rooms)\n", NM - nreg, R);

  if (o->have_share) {
    unsigned amb;
    const unsigned om = observed_mask(cf, &amb);
    long near = 0;
    for (int r = 0; r < R; r++) {
      int ok = 1;
      for (int a = 0; a < g->A && ok; a++)
        ok = fabs(100.0 * (double)rs.room[r].full[a] / (double)RT - (double)o->share_bp[a] / 100.0) <=
             op->abc_tol;
      near += ok;
    }
    printf("\nHow likely was what actually happened, before the reveal?\n");
    snprintf(b2, sizeof b2, "  P(regime = %s)", regime_str(g, om, b1, sizeof b1));
    print_prob(b2, rc[om], R);
    snprintf(b2, sizeof b2, "  P(every share within %.1f pts of the real ones)", op->abc_tol);
    print_prob(b2, near, R);
  }

  double *sh = xmalloc(sizeof(double) * (size_t)R), *tmp = xmalloc(sizeof(double) * (size_t)R);
  printf("\nOwnership distribution (%% of all coins in the room)\n");
  printf("  %-11s %6s %6s %6s %6s   %-10s %8s %9s\n", "asset", "mean", "p5", "p50", "p95", "cliff",
         "p50-cliff", "P(+-3pts)");
  for (int a = 0; a < g->A; a++) {
    double mean = 0.0;
    for (int r = 0; r < R; r++) mean += (sh[r] = 100.0 * (double)rs.room[r].full[a] / (double)RT);
    mean /= R;
    const double p5 = quantile(sh, R, 0.05, tmp), p50 = quantile(sh, R, 0.5, tmp),
                 p95 = quantile(sh, R, 0.95, tmp);
    int best = -1;
    for (int f = 0; f < g->F; f++)
      if (g->cliff[f].asset == a && (best < 0 || fabs(p50 - (double)g->cliff[f].bp / 100.0) <
                                                     fabs(p50 - (double)g->cliff[best].bp / 100.0)))
        best = f;
    printf("  %-11s %6.1f %6.1f %6.1f %6.1f   ", g->asset[a], mean, p5, p50, p95);
    if (best < 0) {
      printf("%-10s\n", "-");
      continue;
    }
    const double thr = (double)g->cliff[best].bp / 100.0;
    long close = 0, on = 0;
    for (int r = 0; r < R; r++) {
      close += fabs(sh[r] - thr) <= 3.0;
      on += (rs.room[r].full_mask >> best) & 1u;
    }
    printf("%-10s %+8.1f %9.3f%s\n", g->cliff[best].label, p50 - thr, (double)close / R,
           is_coin_flip((double)on / R) ? "   <- coin flip"
           : fabs(p50 - thr) < 3.0      ? "   <- near the cliff, but decided"
                                        : "");
  }

  Named ports[MAXPORT];
  const int np = reference_portfolios(cf, op, ports, MAXPORT);
  PStat *ps = xcalloc((size_t)np, sizeof(PStat));
  double *rsum = xcalloc((size_t)np * NM, sizeof(double));
  long *rn = xcalloc((size_t)np * NM, sizeof(long));
  OMP(omp parallel) {
    double *scr = xmalloc(sizeof(double) * (size_t)R);
    OMP(omp for schedule(dynamic, 1))
    for (int i = 0; i < np; i++)
      eval_portfolio(&rs, g, g->scoring, ports[i].p, 1, scr, &ps[i], rsum + (size_t)i * NM,
                     rn + (size_t)i * NM);
    free(scr);
  }
  printf("\nPortfolios (score = %s; the same %d rooms for every portfolio)\n", SCORING_NAME[g->scoring], R);
  print_pstat_header();
  for (int i = 0; i < np; i++) print_pstat_row(ports[i].name, ports[i].p, g->A, &ps[i], g->scoring);

  /* Columns: every regime that occurs in >= 1% of rooms for ANY portfolio. Your
   * own coins are in the room here, so a portfolio can land in a regime that the
   * all-crowd forecast above rarely or never shows (e.g. 100 coins on one asset
   * can push it over its cliff by themselves). */
  int cols[8], nc = 0;
  long *maxn = xcalloc((size_t)NM, sizeof(long));
  for (int i = 0; i < np; i++)
    for (int m = 0; m < NM; m++)
      if (rn[(size_t)i * NM + m] > maxn[m]) maxn[m] = rn[(size_t)i * NM + m];
  for (int m = 0; m < NM; m++) {
    if (100 * maxn[m] < R || nc == 8) continue;
    int pos = nc++; /* order: most common in the all-crowd room first */
    while (pos > 0 &&
           (rc[cols[pos - 1]] < rc[m] || (rc[cols[pos - 1]] == rc[m] && maxn[cols[pos - 1]] < maxn[m]))) {
      cols[pos] = cols[pos - 1];
      pos--;
    }
    cols[pos] = m;
  }
  free(maxn);
  printf("\nExpected score in each regime. Here the regime includes the portfolio's OWN coins, so a\n"
         "regime can matter for a portfolio even if the all-crowd forecast above rarely shows it\n");
  for (int j = 0; j < nc; j++)
    printf("  R%d = %-34s P(all-crowd room) = %.3f, pays %s\n", j + 1,
           regime_str(g, (unsigned)cols[j], b1, sizeof b1), (double)rc[cols[j]] / R,
           mult_str(g, (unsigned)cols[j], b2, sizeof b2));
  printf("  %-16s", "portfolio");
  for (int j = 0; j < nc; j++) printf("   R%d  ", j + 1);
  printf("\n");
  for (int i = 0; i < np; i++) {
    printf("  %-16.16s", ports[i].name);
    for (int j = 0; j < nc; j++) {
      const long cnt = rn[(size_t)i * NM + cols[j]];
      if (cnt)
        printf(" %6.1f", rsum[(size_t)i * NM + cols[j]] / cnt);
      else
        printf(" %6s", "-");
    }
    printf("\n");
  }

  printf("\nConsistency check for '%s' (%s)\n", ports[0].name, alloc_str(ports[0].p, g->A, b1, sizeof b1));
  consistency_check(&rs, g, ports[0].p, 1);
  built_for(g, ports[0].p, rsum, rn, R, ps[0].mean);

  free(sh);
  free(tmp);
  free(ps);
  free(rsum);
  free(rn);
  free(rc);
  free(order);
  roomset_free(&rs);
  return 0;
}

/* ------------------------------------------------------------- calibrate
 * Rejection ABC (approximate Bayesian computation), as in the spec:
 *   1. draw a crowd mix (group shares + archetype weights) from the prior;
 *   2. simulate a room of the real size (470) with it;
 *   3. accept the mix if the room looks like what actually happened:
 *        - every published share within --abc-tol points (default 1.5),
 *        - the same regime (the same cliffs crossed),
 *        - each listed common answer sent by a plausible number of players,
 *          |simulated - real| <= 2 sqrt(real) + 2;
 *        - optional (--abc-dupes 1): no other answer sent by more than
 *          others_max + 2 players. Off by default because it makes
 *          acceptance ~130x rarer; it is always reported as a check.
 * The accepted mixes are draws from the posterior: crowds that could have
 * produced the real room. The acceptance rate is itself an answer: the
 * prior probability of a room like the real one.
 *
 * Pre-screen (pure speed-up): before simulating 470 players, compute what
 * the mix EXPECTS -- each share's mean and sd, the expected number of copies
 * of each exact archetype -- and skip mixes more than z = 4 sd from passing.
 * That changes the outcome with probability of order 1e-4 per draw.
 *
 * (An adaptive importance-sampling variant was tried and dropped: on Day 6
 * it gave an effective sample of 64 in 23s versus 336 in 11s for this.) */

enum { REJ_NONE, REJ_PRESCREEN, REJ_SHARE, REJ_REGIME, REJ_COUNT, REJ_DUPES, REJ_RANK, REJ_N };

typedef struct {
  double share[MAXA];
  int cnt[MAXCOUNT], maxdup, rank_myvalue, above_best, tie_best;
  unsigned mask;
} AbcInfo;

typedef struct { /* exact archetypes grouped by the allocation they copy */
  int ncodes;
  int code_of[MAXARCH]; /* archetype k -> its distinct allocation, or -1        */
  int listed[MAXARCH];  /* distinct allocation -> its 'count' line, or -1       */
} AbcPre;

static void abc_pre_init(const Config *cf, AbcPre *pre) {
  const Crowd *c = &cf->c;
  const Observed *o = &cf->o;
  uint64_t codes[MAXARCH];
  pre->ncodes = 0;
  for (int k = 0; k < c->NA; k++) {
    pre->code_of[k] = -1;
    if (c->arch[k].kind != K_EXACT) continue;
    const uint64_t code = alloc_code(c->arch[k].alloc, cf->g.A, cf->g.coins);
    int j = 0;
    while (j < pre->ncodes && codes[j] != code) j++;
    if (j == pre->ncodes) {
      codes[j] = code;
      pre->listed[j] = -1;
      for (int q = 0; q < o->ncount; q++)
        if (o->count_code[q] == code) pre->listed[j] = q;
      pre->ncodes++;
    }
    pre->code_of[k] = j;
  }
}

static double count_tol(const Opts *op, double obs) { return op->abc_count_z * sqrt(obs > 1 ? obs : 1) + 2; }

/* 1 if a mix with archetype weights w cannot plausibly pass. */
static int abc_prescreen(const Config *cf, const Opts *op, const AbcPre *pre, int n, const double *w) {
  const Crowd *c = &cf->c;
  const Observed *o = &cf->o;
  const int coins = cf->g.coins;
  const double z = op->prescreen_z;
  for (int a = 0; a < cf->g.A; a++) { /* share of asset a: mean and sd for an n-player room */
    double mu = 0.0, m2 = 0.0;
    for (int k = 0; k < c->NA; k++) {
      mu += w[k] * c->arch[k].mean[a];
      m2 += w[k] * c->arch[k].m2[a];
    }
    const double var = m2 - mu * mu, sd = 100.0 * sqrt((var > 0 ? var : 0) / n) / coins;
    if (fabs(100.0 * mu / coins - (double)o->share_bp[a] / 100.0) > op->abc_tol + z * sd) return 1;
  }
  double lam[MAXARCH] = {0}; /* expected exact copies of each distinct allocation */
  for (int k = 0; k < c->NA; k++)
    if (pre->code_of[k] >= 0) lam[pre->code_of[k]] += n * w[k];
  for (int j = 0; j < pre->ncodes; j++) {
    const double sl = sqrt(lam[j]);
    if (pre->listed[j] >= 0) {
      const double obs = o->count_n[pre->listed[j]], tol = count_tol(op, obs);
      if (lam[j] - z * sl > obs + tol || lam[j] + z * sl + 2 < obs - tol) return 1;
    } else if (op->abc_dupes && o->others_max >= 0 && lam[j] - z * sl > o->others_max + op->dup_slack) {
      return 1;
    }
  }
  return 0;
}

static int count_code(const uint64_t *codes, int n, uint64_t c) {
  int lo = 0, hi = n;
  while (lo < hi) {
    const int mid = (lo + hi) / 2;
    if (codes[mid] < c)
      lo = mid + 1;
    else
      hi = mid;
  }
  int k = 0;
  while (lo + k < n && codes[lo + k] == c) k++;
  return k;
}

/* One ABC draw d: a mix from the prior, the pre-screen, a simulated room and
 * the tests. Returns REJ_NONE if accepted; fills w and (if given) info. */
static int abc_draw(const Config *cf, const Opts *op, const AbcPre *pre, long d, int n, unsigned omask,
                    double *w, int *alloc, uint64_t *codes, AbcInfo *info) {
  const Game *g = &cf->g;
  const Observed *o = &cf->o;
  const int A = g->A, coins = g->coins;
  const int64_t RT = (int64_t)n * coins;
  Rng r;
  rng_init(&r, op->seed, STREAM_ABC, (uint64_t)d);
  crowd_draw_weights(&cf->c, &r, w);
  if (op->prescreen_z > 0 && abc_prescreen(cf, op, pre, n, w)) return REJ_PRESCREEN;
  draw_players(&cf->c, A, coins, w, n, &r, alloc, NULL);
  int64_t tot[MAXA] = {0};
  for (int i = 0; i < n; i++)
    for (int a = 0; a < A; a++) tot[a] += alloc[(size_t)i * A + a];
  double share[MAXA];
  for (int a = 0; a < A; a++) {
    share[a] = 100.0 * (double)tot[a] / (double)RT;
    if (fabs(share[a] - (double)o->share_bp[a] / 100.0) > op->abc_tol) return REJ_SHARE;
  }
  const unsigned mask = regime_of(g, tot, RT);
  if (op->abc_regime && mask != omask) return REJ_REGIME;
  for (int i = 0; i < n; i++) codes[i] = alloc_code(alloc + (size_t)i * A, A, coins);
  qsort(codes, (size_t)n, sizeof *codes, cmp_u64);
  int cnt[MAXCOUNT] = {0};
  for (int j = 0; j < o->ncount; j++) {
    cnt[j] = count_code(codes, n, o->count_code[j]);
    if (fabs(cnt[j] - (double)o->count_n[j]) > count_tol(op, o->count_n[j])) return REJ_COUNT;
  }
  int maxdup = 0; /* the most common answer that is NOT one of the listed ones */
  for (int i = 0; i < n;) {
    int j = i, listed = 0;
    while (j < n && codes[j] == codes[i]) j++;
    for (int q = 0; q < o->ncount; q++) listed |= codes[i] == o->count_code[q];
    if (!listed && j - i > maxdup) maxdup = j - i;
    i = j;
  }
  if (op->abc_dupes && o->others_max >= 0 && maxdup > o->others_max + op->dup_slack) return REJ_DUPES;
  const int64_t vmy = llround(o->myvalue * MSCALE);
  const int64_t vb = o->have_best ? value_of(g, o->best, mask) : 0;
  int above = 0, ab = 0, tb = 0;
  if (info || op->abc_rank)
    for (int i = 0; i < n; i++) {
      const int64_t v = value_of(g, alloc + (size_t)i * A, mask);
      above += v > vmy;
      ab += v > vb;
      tb += v == vb;
    }
  /* optional: your value must rank within n/20 places of your real rank */
  if (op->abc_rank && o->have_myvalue && o->myrank > 0 && abs(1 + above - o->myrank) > n / 20)
    return REJ_RANK;
  if (info) {
    memcpy(info->share, share, sizeof share);
    memcpy(info->cnt, cnt, sizeof cnt);
    info->maxdup = maxdup;
    info->mask = mask;
    info->rank_myvalue = 1 + above;
    info->above_best = ab;
    info->tie_best = tb;
  }
  return REJ_NONE;
}

/* mean and 5% / 50% / 95% quantiles of x[0..n) */
static void summarise(const double *x, int n, double *tmp, double *mean, double *q05, double *q50,
                      double *q95) {
  double s = 0.0;
  for (int i = 0; i < n; i++) s += x[i];
  *mean = s / n;
  *q05 = quantile(x, n, 0.05, tmp);
  *q50 = quantile(x, n, 0.50, tmp);
  *q95 = quantile(x, n, 0.95, tmp);
}

static void posterior_save(const char *path, const Config *cf, const double *W, long na, long D,
                           const Opts *op) {
  FILE *f = fopen(path, "w");
  if (!f) die("cannot write '%s'", path);
  const int NA = cf->c.NA;
  fprintf(f, "# crowdsim posterior: crowd mixes accepted by --mode calibrate\n");
  fprintf(f, "# config: %s | seed %llu | tolerance %.2f pts | accepted %ld of %ld prior draws\n", cf->g.name,
          (unsigned long long)op->seed, op->abc_tol, na, D);
  fprintf(f, "names");
  for (int k = 0; k < NA; k++) fprintf(f, " %s", cf->c.arch[k].name);
  fprintf(f, "\n");
  for (long i = 0; i < na; i++) {
    fprintf(f, "w");
    for (int k = 0; k < NA; k++) fprintf(f, " %.6g", W[(size_t)i * NA + k]);
    fprintf(f, "\n");
  }
  fclose(f);
}

static void posterior_load(const char *path, const Config *cf, Posterior *post) {
  char *text = read_file(path), *line = text;
  const int NA = cf->c.NA;
  long cap = 64;
  int named = 0;
  post->NA = NA;
  post->nvec = 0;
  post->w = xmalloc(sizeof(double) * (size_t)cap * NA);
  while (line && *line) {
    char *eol = strchr(line, '\n');
    if (eol) *eol = 0;
    char *cur = line, *t = next_token(&cur);
    if (t && !strcmp(t, "names")) {
      for (int k = 0; k < NA; k++) {
        t = next_token(&cur);
        if (!t || strcmp(t, cf->c.arch[k].name))
          die("%s: archetype list does not match the config (re-run calibrate)", path);
      }
      if (next_token(&cur)) die("%s: more archetypes than the config has", path);
      named = 1;
    } else if (t && !strcmp(t, "w")) {
      if (post->nvec == cap) post->w = xrealloc(post->w, sizeof(double) * (size_t)(cap *= 2) * NA);
      double s = 0.0;
      for (int k = 0; k < NA; k++) {
        t = next_token(&cur);
        if (!t) die("%s: short weight line", path);
        s += post->w[(size_t)post->nvec * NA + k] = strtod(t, NULL);
      }
      for (int k = 0; k < NA; k++) post->w[(size_t)post->nvec * NA + k] /= s > 0 ? s : 1;
      post->nvec++;
    }
    line = eol ? eol + 1 : NULL;
  }
  free(text);
  if (!named || post->nvec == 0) die("%s: no posterior weights found", path);
}

static int mode_calibrate(const Config *cf, const Opts *op) {
  const Game *g = &cf->g;
  const Crowd *c = &cf->c;
  const Observed *o = &cf->o;
  if (!o->have_share) die("calibrate needs a 'share' line in [observed]");
  const int n = o->n > 0 ? o->n : g->n, A = g->A, NA = c->NA;
  const long D = op->abc_draws;
  unsigned amb;
  const unsigned omask = observed_mask(cf, &amb);
  char b1[200], b2[64];

  printf("CALIBRATE: rejection ABC -- which crowd mixes could have produced the real room?\n");
  printf("Draw %ld crowd mixes from the prior; simulate each as a room of %d players; accept it if\n", D, n);
  printf("  every share is within %.1f pts of ", op->abc_tol);
  for (int a = 0; a < A; a++) printf("%s%.1f", a ? "/" : "", (double)o->share_bp[a] / 100.0);
  printf("\n");
  if (op->abc_regime) printf("  the regime is the real one: %s\n", regime_str(g, omask, b1, sizeof b1));
  if (o->ncount)
    printf("  each listed common answer is sent by |simulated - real| <= %.0f sqrt(real) + 2 players\n",
           op->abc_count_z);
  if (op->abc_dupes && o->others_max >= 0)
    printf("  no other answer is sent by more than %d players (real: at most %d)\n",
           o->others_max + op->dup_slack, o->others_max);
  if (op->abc_rank && o->have_myvalue && o->myrank > 0)
    printf("  a %.1f-coin plan ranks within %d places of %d\n", o->myvalue, n / 20, o->myrank);
  printf("\n");
  print_crowd_prior(c, op->seed);

  AbcPre pre;
  abc_pre_init(cf, &pre);
  const double t0 = wall_seconds();
  unsigned char *res = xmalloc((size_t)D);
  OMP(omp parallel) {
    double *w = xmalloc(sizeof(double) * (size_t)NA);
    int *alloc = xmalloc(sizeof(int) * (size_t)n * A);
    uint64_t *codes = xmalloc(sizeof(uint64_t) * (size_t)n);
    OMP(omp for schedule(dynamic, 256))
    for (long d = 0; d < D; d++)
      res[d] = (unsigned char)abc_draw(cf, op, &pre, d, n, omask, w, alloc, codes, NULL);
    free(w);
    free(alloc);
    free(codes);
  }
  long why[REJ_N] = {0}, na = 0;
  for (long d = 0; d < D; d++) why[res[d]]++;
  long *acc = xmalloc(sizeof(long) * (size_t)(why[REJ_NONE] + 1));
  for (long d = 0; d < D; d++)
    if (res[d] == REJ_NONE) acc[na++] = d;
  free(res);
  static const char *const WHY[REJ_N] = {"accepted",
                                         "pre-screen: expected room hopeless",
                                         "a share more than tol away",
                                         "wrong regime",
                                         "common-answer counts implausible",
                                         "another answer too common",
                                         "your value ranks too far off"};
  for (int k = 1; k < REJ_N; k++)
    if ((k != REJ_DUPES || op->abc_dupes) && (k != REJ_RANK || op->abc_rank))
      printf("  rejected  %-36s %9ld\n", WHY[k], why[k]);
  const double pa = (double)na / D;
  printf("  %-46s %9ld   (%.2f%%)   %.1fs\n\n", "ACCEPTED", na, 100 * pa, wall_seconds() - t0);
  printf("How likely was a room like the real one under the prior? P = %.2e (se %.1e),\n", pa,
         sqrt(pa * (1 - pa) / D));
  printf("i.e. about 1 simulated room in %.0f looks like it.\n\n", pa > 0 ? 1 / pa : 0.0);
  if (na < 2) {
    printf("Too few accepted mixes. Widen --abc-tol, raise --abc-draws, or rethink the prior.\n");
    free(acc);
    return 1;
  }

  /* Re-simulate the accepted draws (same streams -> same rooms) and record them. */
  AbcInfo *info = xmalloc(sizeof(AbcInfo) * (size_t)na);
  double *W = xmalloc(sizeof(double) * (size_t)na * NA);
  OMP(omp parallel) {
    int *alloc = xmalloc(sizeof(int) * (size_t)n * A);
    uint64_t *codes = xmalloc(sizeof(uint64_t) * (size_t)n);
    OMP(omp for schedule(dynamic, 4))
    for (long i = 0; i < na; i++)
      abc_draw(cf, op, &pre, acc[i], n, omask, W + (size_t)i * NA, alloc, codes, &info[i]);
    free(alloc);
    free(codes);
  }

  const int ni = (int)na;
  double *x = xmalloc(sizeof(double) * (size_t)na), *tmp = xmalloc(sizeof(double) * (size_t)na);
  double mean, q05, q50, q95, gsum = 0;
  for (int k = 0; k < c->G; k++) gsum += c->gmean[k];
  printf("Accepted group shares (the posterior)   prior mean   posterior mean     5%%      95%%\n");
  for (int k = 0; k < c->G; k++) {
    for (long i = 0; i < na; i++) {
      x[i] = 0;
      for (int j = 0; j < NA; j++)
        if (c->arch[j].group == k) x[i] += W[(size_t)i * NA + j];
    }
    summarise(x, ni, tmp, &mean, &q05, &q50, &q95);
    printf("  %-38s %9.3f %14.3f %8.3f %8.3f\n", c->gname[k], c->gmean[k] / gsum, mean, q05, q95);
  }

  double *pm = xmalloc(sizeof(double) * (size_t)NA);
  int *ord = xmalloc(sizeof(int) * (size_t)NA);
  for (int j = 0; j < NA; j++) {
    pm[j] = 0;
    for (long i = 0; i < na; i++) pm[j] += W[(size_t)i * NA + j] / na;
    int pos = j;
    while (pos > 0 && pm[ord[pos - 1]] < pm[j]) {
      ord[pos] = ord[pos - 1];
      pos--;
    }
    ord[pos] = j;
  }
  printf("\nAccepted archetype weights (share of the room), largest posterior mean first\n");
  printf("  %-17s %-7s %-7s %-15s %7s %7s %7s %7s\n", "archetype", "group", "kind", "allocation", "prior",
         "post", "5%", "95%");
  for (int q = 0; q < NA; q++) {
    const int j = ord[q];
    const Arch *ar = &c->arch[j];
    double gw = 0;
    for (int k = 0; k < NA; k++)
      if (c->arch[k].group == ar->group) gw += c->arch[k].weight;
    for (long i = 0; i < na; i++) x[i] = W[(size_t)i * NA + j];
    summarise(x, ni, tmp, &mean, &q05, &q50, &q95);
    printf("  %-17.17s %-7.7s %-7s %-15s %7.4f %7.4f %7.4f %7.4f\n", ar->name, c->gname[ar->group],
           KIND_NAME[ar->kind], ar->kind == K_RANDOM ? "-" : alloc_str(ar->alloc, A, b2, sizeof b2),
           c->gmean[ar->group] / gsum * ar->weight / gw, pm[j], q05, q95);
  }

  printf("\nPosterior predictive checks (accepted rooms vs what happened)\n");
  printf("  %-26s", "share of the room (%)");
  for (int a = 0; a < A; a++) printf(" %10.10s", g->asset[a]);
  printf("\n  %-26s", "accepted rooms (mean)");
  for (int a = 0; a < A; a++) {
    double s = 0;
    for (long i = 0; i < na; i++) s += info[i].share[a];
    printf(" %10.1f", s / na);
  }
  printf("\n  %-26s", "real");
  for (int a = 0; a < A; a++) printf(" %10.1f", (double)o->share_bp[a] / 100.0);
  printf("\n");
  for (int j = 0; j < o->ncount; j++) {
    for (long i = 0; i < na; i++) x[i] = info[i].cnt[j];
    summarise(x, ni, tmp, &mean, &q05, &q50, &q95);
    printf("  %-14s sent by %5.1f players [90%%: %2.0f-%2.0f]   real %d\n",
           alloc_str(o->count_alloc[j], A, b2, sizeof b2), mean, q05, q95, o->count_n[j]);
  }
  for (long i = 0; i < na; i++) x[i] = info[i].maxdup;
  summarise(x, ni, tmp, &mean, &q05, &q50, &q95);
  printf("  most common OTHER answer: %.1f players [90%%: %.0f-%.0f]   real: at most %d%s\n", mean, q05, q95,
         o->others_max,
         o->others_max >= 0 && q50 > o->others_max ? "   <- the model copies AI answers too exactly" : "");
  if (o->have_myvalue && o->myrank > 0) {
    long near = 0;
    for (long i = 0; i < na; i++) {
      x[i] = info[i].rank_myvalue;
      near += abs(info[i].rank_myvalue - o->myrank) <= n / 20;
    }
    summarise(x, ni, tmp, &mean, &q05, &q50, &q95);
    printf("  a %.1f-coin plan ranks %.0fth [90%%: %.0f-%.0f]   real: %dth   (within %d places in %.0f%% of "
           "rooms)\n",
           o->myvalue, q50, q05, q95, o->myrank, n / 20, 100.0 * near / na);
  }
  if (o->have_best) {
    long top = 0;
    for (long i = 0; i < na; i++) {
      top += info[i].above_best == 0;
      x[i] = info[i].tie_best;
    }
    summarise(x, ni, tmp, &mean, &q05, &q50, &q95);
    printf("  %s is the top value in %.0f%% of rooms, shared by %.0f players (median; real %d)\n",
           alloc_str(o->best, A, b2, sizeof b2), 100.0 * top / na, q50, o->bestcount);
    if (op->abc_regime)
      printf(
          "    (not an independent check: requiring the real regime already fixes which asset pays most)\n");
  }
  if (op->save) {
    posterior_save(op->save, cf, W, na, D, op);
    printf("\nSaved the %ld accepted crowd mixes to %s (reuse them with --posterior %s)\n", na, op->save,
           op->save);
  }
  free(x);
  free(tmp);
  free(pm);
  free(ord);
  free(info);
  free(W);
  free(acc);
  return 0;
}

/* ---------------------------------------------------------- the optimiser
 * Every evaluated portfolio goes into a hash table (Store) keyed by its
 * allocation code, so nothing is evaluated twice. */

typedef struct {
  long n, cap, nslot;
  uint64_t *code;
  double *mean, *p10;
  long *slot; /* open addressing: index + 1, 0 = empty */
} Store;

static uint64_t mix64(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  return x ^ (x >> 33);
}

static void store_rehash(Store *s) {
  free(s->slot);
  s->nslot = 1;
  while (s->nslot < 2 * s->cap) s->nslot <<= 1;
  s->slot = xcalloc((size_t)s->nslot, sizeof(long));
  for (long i = 0; i < s->n; i++) {
    uint64_t h = mix64(s->code[i]) & (uint64_t)(s->nslot - 1);
    while (s->slot[h]) h = (h + 1) & (uint64_t)(s->nslot - 1);
    s->slot[h] = i + 1;
  }
}

static void store_init(Store *s, long cap) {
  memset(s, 0, sizeof *s);
  s->cap = cap > 16 ? cap : 16;
  s->code = xmalloc(sizeof(uint64_t) * (size_t)s->cap);
  s->mean = xmalloc(sizeof(double) * (size_t)s->cap);
  s->p10 = xmalloc(sizeof(double) * (size_t)s->cap);
  store_rehash(s);
}

static void store_free(Store *s) {
  free(s->code);
  free(s->mean);
  free(s->p10);
  free(s->slot);
}

static long store_find(const Store *s, uint64_t code) {
  uint64_t h = mix64(code) & (uint64_t)(s->nslot - 1);
  while (s->slot[h]) {
    const long i = s->slot[h] - 1;
    if (s->code[i] == code) return i;
    h = (h + 1) & (uint64_t)(s->nslot - 1);
  }
  return -1;
}

static long store_add(Store *s, uint64_t code, double mean, double p10) {
  long i = store_find(s, code);
  if (i >= 0) {
    s->mean[i] = mean;
    s->p10[i] = p10;
    return i;
  }
  if (s->n == s->cap) {
    s->cap *= 2;
    s->code = xrealloc(s->code, sizeof(uint64_t) * (size_t)s->cap);
    s->mean = xrealloc(s->mean, sizeof(double) * (size_t)s->cap);
    s->p10 = xrealloc(s->p10, sizeof(double) * (size_t)s->cap);
    store_rehash(s);
  }
  i = s->n++;
  s->code[i] = code;
  s->mean[i] = mean;
  s->p10[i] = p10;
  uint64_t h = mix64(code) & (uint64_t)(s->nslot - 1);
  while (s->slot[h]) h = (h + 1) & (uint64_t)(s->nslot - 1);
  s->slot[h] = i + 1;
  return i;
}

/* is entry i better than entry j? by_p10 = 0: mean first, then p10;
 * by_p10 = 1: p10 first, then mean; finally the code, for determinism. */
static int store_better(const Store *s, long i, long j, int by_p10) {
  const double a1 = by_p10 ? s->p10[i] : s->mean[i], b1 = by_p10 ? s->p10[j] : s->mean[j];
  const double a2 = by_p10 ? s->mean[i] : s->p10[i], b2 = by_p10 ? s->mean[j] : s->p10[j];
  if (a1 != b1) return a1 > b1;
  if (a2 != b2) return a2 > b2;
  return s->code[i] < s->code[j];
}

static int store_top(const Store *s, int by_p10, int k, long *idx) {
  int cnt = 0;
  for (long i = 0; i < s->n; i++) {
    int pos = cnt;
    while (pos > 0 && store_better(s, i, idx[pos - 1], by_p10)) pos--;
    if (pos >= k) continue;
    if (cnt < k) cnt++;
    memmove(idx + pos + 1, idx + pos, sizeof(long) * (size_t)(cnt - 1 - pos));
    idx[pos] = i;
  }
  return cnt;
}

static long binom_l(int n, int k) {
  if (k < 0 || k > n) return 0;
  long r = 1;
  for (int i = 1; i <= k; i++) r = r * (n - k + i) / i;
  return r;
}

static void simplex_rec(int A, int a, int left, int step, int *cur, int *out, long *k) {
  if (a == A - 1) {
    cur[a] = left * step;
    memcpy(out + (size_t)(*k) * A, cur, sizeof(int) * (size_t)A);
    (*k)++;
    return;
  }
  for (int u = left; u >= 0; u--) {
    cur[a] = u * step;
    simplex_rec(A, a + 1, left - u, step, cur, out, k);
  }
}

/* Every way to split `coins` into A multiples of `step` (stars and bars):
 * C(coins/step + A - 1, A - 1) portfolios, all-in corners included. */
static long simplex_enumerate(int A, int coins, int step, int **out) {
  if (step < 1 || coins % step) die("--step %d must divide the %d coins", step, coins);
  const long N = binom_l(coins / step + A - 1, A - 1);
  int cur[MAXA];
  long k = 0;
  *out = xmalloc(sizeof(int) * (size_t)N * (size_t)A);
  simplex_rec(A, 0, coins / step, step, cur, *out, &k);
  return k;
}

typedef struct {
  int *v;
  long n, cap;
} IntList;

static void il_push(IntList *l, const int *p, int A) {
  if (l->n == l->cap) {
    l->cap = l->cap ? 2 * l->cap : 1024;
    l->v = xrealloc(l->v, sizeof(int) * (size_t)A * (size_t)l->cap);
  }
  memcpy(l->v + (size_t)l->n * A, p, sizeof(int) * (size_t)A);
  l->n++;
}

/* all step-1 portfolios within +-rad coins of centre c in every asset */
static void box_rec(const Game *g, const int *c, int rad, int a, int left, int *cur, const Store *done,
                    Store *queued, IntList *out) {
  const int A = g->A;
  if (a == A - 1) {
    if (abs(left - c[a]) > rad) return;
    cur[a] = left;
    const uint64_t code = alloc_code(cur, A, g->coins);
    if (store_find(done, code) >= 0 || store_find(queued, code) >= 0) return;
    store_add(queued, code, 0, 0);
    il_push(out, cur, A);
    return;
  }
  const int lo = c[a] - rad > 0 ? c[a] - rad : 0, hi = c[a] + rad < left ? c[a] + rad : left;
  for (int x = lo; x <= hi; x++) {
    cur[a] = x;
    box_rec(g, c, rad, a + 1, left - x, cur, done, queued, out);
  }
}

static void eval_list(const Config *cf, const RoomSet *rs, const int *list, long N, double *mean,
                      double *p10) {
  OMP(omp parallel) {
    double *scr = xmalloc(sizeof(double) * (size_t)rs->R);
    PStat ps;
    OMP(omp for schedule(dynamic, 64))
    for (long i = 0; i < N; i++) {
      eval_portfolio(rs, &cf->g, cf->g.scoring, list + (size_t)i * cf->g.A, 0, scr, &ps, NULL, NULL);
      mean[i] = ps.mean;
      p10[i] = ps.p10;
    }
    free(scr);
  }
}

static long ensure_eval(const Config *cf, const RoomSet *rs, Store *st, const int *p, double *scratch,
                        long *nevals) {
  const uint64_t code = alloc_code(p, cf->g.A, cf->g.coins);
  const long i = store_find(st, code);
  if (i >= 0) return i;
  PStat ps;
  eval_portfolio(rs, &cf->g, cf->g.scoring, p, 0, scratch, &ps, NULL, NULL);
  (*nevals)++;
  return store_add(st, code, ps.mean, ps.p10);
}

/* Hill-climb with one-coin moves (take a coin from asset i, give it to
 * asset j) until no move improves the objective. */
static void polish(const Config *cf, const RoomSet *rs, Store *st, long start, int by_p10, double *scratch,
                   long *nevals) {
  const int A = cf->g.A;
  int cur[MAXA];
  long ci = start;
  alloc_decode(st->code[ci], A, cf->g.coins, cur);
  for (int it = 0; it < 2000; it++) {
    long best = ci;
    for (int i = 0; i < A; i++) {
      if (!cur[i]) continue;
      for (int j = 0; j < A; j++) {
        if (j == i) continue;
        cur[i]--;
        cur[j]++;
        const long k = ensure_eval(cf, rs, st, cur, scratch, nevals);
        if (store_better(st, k, best, by_p10)) best = k;
        cur[i]++;
        cur[j]--;
      }
    }
    if (best == ci) break;
    ci = best;
    alloc_decode(st->code[ci], A, cf->g.coins, cur);
  }
}

typedef struct {
  Store st;
  long n_coarse, n_refine, n_polish;
  double t_coarse, t_refine, t_polish;
  int k;
  long top_mean[MAXTOP], top_p10[MAXTOP]; /* indices into st */
} OptRun;

/* Coarse grid over the WHOLE simplex -> refine at step 1 around the best
 * `ncent` by mean and by p10 -> hill-climb polish -> top-k lists. */
static void optimise_core(const Config *cf, const RoomSet *rs, int step, int k, int ncent, OptRun *run,
                          int verbose) {
  const Game *g = &cf->g;
  const int A = g->A;
  double t = wall_seconds();
  memset(run, 0, sizeof *run);
  if (k > MAXTOP) k = MAXTOP;
  if (ncent > MAXTOP) ncent = MAXTOP;

  int *grid;
  const long G = simplex_enumerate(A, g->coins, step, &grid);
  double *mean = xmalloc(sizeof(double) * (size_t)G), *p10 = xmalloc(sizeof(double) * (size_t)G);
  eval_list(cf, rs, grid, G, mean, p10);
  store_init(&run->st, G + 4096);
  for (long i = 0; i < G; i++)
    store_add(&run->st, alloc_code(grid + (size_t)i * A, A, g->coins), mean[i], p10[i]);
  free(grid);
  free(mean);
  free(p10);
  run->n_coarse = G;
  run->t_coarse = wall_seconds() - t;
  if (verbose)
    printf("  coarse   every split in steps of %d coins: %ld portfolios, all-in corners included  (%.1fs)\n",
           step, G, run->t_coarse);

  t = wall_seconds();
  long cm[MAXTOP], cp[MAXTOP];
  const int nm = store_top(&run->st, 0, ncent, cm), npp = store_top(&run->st, 1, ncent, cp);
  if (step > 1) {
    const int rad = step / 2 > 0 ? step / 2 : 1;
    Store queued;
    IntList list = {NULL, 0, 0};
    int c[MAXA], cur[MAXA];
    store_init(&queued, 4096);
    for (int i = 0; i < nm + npp; i++) {
      alloc_decode(run->st.code[i < nm ? cm[i] : cp[i - nm]], A, g->coins, c);
      box_rec(g, c, rad, 0, g->coins, cur, &run->st, &queued, &list);
    }
    double *m2 = xmalloc(sizeof(double) * (size_t)(list.n + 1)),
           *q2 = xmalloc(sizeof(double) * (size_t)(list.n + 1));
    eval_list(cf, rs, list.v, list.n, m2, q2);
    for (long i = 0; i < list.n; i++)
      store_add(&run->st, alloc_code(list.v + (size_t)i * A, A, g->coins), m2[i], q2[i]);
    run->n_refine = list.n;
    free(m2);
    free(q2);
    free(list.v);
    store_free(&queued);
  }
  run->t_refine = wall_seconds() - t;
  if (verbose)
    printf("  refine   step 1, +-%d coins around the top %d by mean and by p10: %ld new  (%.1fs)\n",
           step > 1 ? (step / 2 > 0 ? step / 2 : 1) : 0, ncent, run->n_refine, run->t_refine);

  t = wall_seconds();
  double *scratch = xmalloc(sizeof(double) * (size_t)rs->R);
  for (int by = 0; by < 2; by++) {
    long start[5];
    const int ns = store_top(&run->st, by, 5, start);
    for (int i = 0; i < ns; i++) polish(cf, rs, &run->st, start[i], by, scratch, &run->n_polish);
  }
  free(scratch);
  run->t_polish = wall_seconds() - t;
  if (verbose)
    printf("  polish   one-coin hill-climb from the best 5 by mean and by p10: %ld new  (%.1fs)\n",
           run->n_polish, run->t_polish);
  run->k = store_top(&run->st, 0, k, run->top_mean);
  store_top(&run->st, 1, k, run->top_p10);
}

/* Every portfolio in the store that no other evaluated portfolio beats on
 * BOTH mean and p10 (on the search rooms): sort by mean, best first, and keep
 * each one whose p10 beats every portfolio before it. */
static const Store *FRONT_ST; /* qsort has no context argument in C11 */
static int front_cmp(const void *x, const void *y) {
  const long a = *(const long *)x, b = *(const long *)y;
  return store_better(FRONT_ST, a, b, 0) ? -1 : store_better(FRONT_ST, b, a, 0) ? 1 : 0;
}

static long store_frontier(const Store *s, long **out) {
  long *idx = xmalloc(sizeof(long) * (size_t)(s->n + 1)), k = 0;
  for (long i = 0; i < s->n; i++) idx[i] = i;
  FRONT_ST = s;
  qsort(idx, (size_t)s->n, sizeof *idx, front_cmp);
  double best = -HUGE_VAL;
  for (long i = 0; i < s->n; i++)
    if (s->p10[idx[i]] > best) {
      best = s->p10[idx[i]];
      idx[k++] = idx[i];
    }
  *out = idx;
  return k;
}

/* Candidates for the frontier: every portfolio that no other beats by at
 * least eps points on BOTH mean and p10 (on the search rooms). With eps = 0
 * this is the frontier itself; eps > 0 keeps the near-misses too, because the
 * search rooms are noisy and a portfolio just behind the frontier there may be
 * on it on fresh rooms. Sweep in order of mean, tracking the best p10 among
 * portfolios whose mean is at least eps higher. */
static long store_near_frontier(const Store *s, double eps, long **out) {
  long *idx = xmalloc(sizeof(long) * (size_t)(s->n + 1)), *keep = xmalloc(sizeof(long) * (size_t)(s->n + 1));
  long k = 0, ptr = 0;
  double maxp = -HUGE_VAL;
  for (long i = 0; i < s->n; i++) idx[i] = i;
  FRONT_ST = s;
  qsort(idx, (size_t)s->n, sizeof *idx, front_cmp);
  for (long t = 0; t < s->n; t++) {
    const long i = idx[t];
    for (; ptr < s->n && s->mean[idx[ptr]] >= s->mean[i] + eps; ptr++)
      if (s->p10[idx[ptr]] > maxp) maxp = s->p10[idx[ptr]];
    if (!(maxp >= s->p10[i] + eps)) keep[k++] = i;
  }
  free(idx);
  *out = keep;
  return k;
}

/* Three independent sets of rooms, so the printed scores are not inflated:
 *   search rooms     find the candidates (every split is scored on them);
 *   selection rooms  rank the finalists and pick the winners;
 *   report rooms     give every number printed for them.
 * Picking the best of many noisy scores and then quoting that same score
 * flatters the winner ("winner's curse"); a third, untouched batch does not. */
typedef struct {
  int p[MAXA];
  double smean, sp10; /* search rooms    */
  PStat sel;          /* selection rooms */
  PStat v;            /* report rooms    */
  double *rsum;
  long *rn;
  int tag; /* 1 your plan, 2 ex-post best */
} Finalist;

static const Finalist *FIN_SORT; /* qsort has no context argument in C11 */
static int fin_cmp_mean(const void *x, const void *y) {
  const Finalist *a = &FIN_SORT[*(const int *)x], *b = &FIN_SORT[*(const int *)y];
  if (a->sel.mean != b->sel.mean) return a->sel.mean < b->sel.mean ? 1 : -1;
  return a->sel.p10 < b->sel.p10 ? 1 : a->sel.p10 > b->sel.p10 ? -1 : 0;
}
static int fin_cmp_p10(const void *x, const void *y) {
  const Finalist *a = &FIN_SORT[*(const int *)x], *b = &FIN_SORT[*(const int *)y];
  if (a->sel.p10 != b->sel.p10) return a->sel.p10 < b->sel.p10 ? 1 : -1;
  return a->sel.mean < b->sel.mean ? 1 : a->sel.mean > b->sel.mean ? -1 : 0;
}

static int fin_add(Finalist *fin, int *nf, int A, const int *p, double smean, double sp10) {
  for (int j = 0; j < *nf; j++)
    if (!memcmp(fin[j].p, p, sizeof(int) * (size_t)A)) return j;
  memcpy(fin[*nf].p, p, sizeof(int) * (size_t)A);
  fin[*nf].smean = smean;
  fin[*nf].sp10 = sp10;
  return (*nf)++;
}

static void print_finalists(const Game *g, const Finalist *f, const int *ord, int k, int nf, int by_p10) {
  char b[64];
  printf("  %3s %-15s %7s %7s | %6s %5s %6s %6s %6s %7s %6s\n", "#", "allocation", "search", "select", "mean",
         "se", "p10", "p50", "p90", "top10%", "P>=90");
  for (int i = 0; i < nf && i < k; i++) {
    const Finalist *x = &f[ord[i]];
    printf("  %3d %-15s %7.1f %7.1f | %6.1f %5.2f %6.1f %6.1f %6.1f %7.3f ", i + 1,
           alloc_str(x->p, g->A, b, sizeof b), by_p10 ? x->sp10 : x->smean, by_p10 ? x->sel.p10 : x->sel.mean,
           x->v.mean, x->v.se, x->v.p10, x->v.p50, x->v.p90, x->v.ptop10);
    if (g->scoring == SC_VALUE)
      printf("%6s", "-");
    else
      printf("%6.3f", x->v.pge90);
    printf("%s\n", x->tag == 1 ? "  <- your plan" : x->tag == 2 ? "  <- ex-post best" : "");
  }
}

static int mode_optimise(const Config *cf, const Opts *op, const Posterior *post) {
  const Game *g = &cf->g;
  const Observed *o = &cf->o;
  const int A = g->A, NM = 1 << g->F;
  const double EPS = 2.0; /* frontier candidates: within 2 points of the search-room frontier */
  const int R = op->rooms > 0 ? op->rooms : 1500, VR = op->val_rooms > 0 ? op->val_rooms : 4000;
  const int step = op->step > 0 ? op->step : 2, K = op->top;
  char b1[160], b2[160];
  printf("OPTIMISE: search the WHOLE simplex (%d coins over %d assets, %ld integer portfolios)\n", g->coins,
         A, binom_l(g->coins + A - 1, A - 1));
  printf("score = %s | crowd = %s | three independent sets of rooms:\n", SCORING_NAME[g->scoring],
         post ? "posterior (calibrated)" : "prior");
  printf("  %d search rooms find candidates, %d selection rooms pick the winners, %d report rooms give\n"
         "  every number in the tables (so the winners' scores are not inflated by having been picked)\n",
         R, VR, VR);
  print_asset_order(g);
  printf("\n");
  const double t0 = wall_seconds();
  RoomSet rs = roomset_build(cf, post, R, g->n, op->seed, STREAM_SEARCH);
  printf("  rooms    %d simulated rooms of %d players  (%.1fs)\n", R, g->n, wall_seconds() - t0);
  OptRun run;
  optimise_core(cf, &rs, step, K, op->centres, &run, 1);
  double tv = wall_seconds();
  RoomSet ss = roomset_build(cf, post, VR, g->n, op->seed, STREAM_VALID);
  RoomSet vs = roomset_build(cf, post, VR, g->n, op->seed, STREAM_REPORT);

  /* The frontier, done properly: take every portfolio within EPS points of the
   * search-room frontier, re-score them all on the selection rooms, and keep
   * the exact frontier there. (Re-scoring all ~317,000 instead finds the same
   * points on Day 6; this costs a fraction of a second instead of ~17 s.) */
  long *near, *front;
  const long nnear = store_near_frontier(&run.st, EPS, &near);
  const long nsfront = store_frontier(&run.st, &front);
  free(front);
  int *nlist = xmalloc(sizeof(int) * (size_t)A * (size_t)(nnear + 1));
  double *nm = xmalloc(sizeof(double) * (size_t)(nnear + 1)),
         *np10 = xmalloc(sizeof(double) * (size_t)(nnear + 1));
  for (long i = 0; i < nnear; i++) alloc_decode(run.st.code[near[i]], A, g->coins, nlist + (size_t)i * A);
  eval_list(cf, &ss, nlist, nnear, nm, np10);
  Store sel;
  store_init(&sel, nnear + 16);
  for (long i = 0; i < nnear; i++)
    store_add(&sel, alloc_code(nlist + (size_t)i * A, A, g->coins), nm[i], np10[i]);
  const long nfront = store_frontier(&sel, &front);

  /* finalists: top K by mean, top K by p10, the selection-room frontier, your
   * plan and the ex-post best */
  Finalist *fin = xcalloc((size_t)(2 * K + nfront + 2), sizeof(Finalist));
  int nf = 0, p[MAXA];
  double *scratch = xmalloc(sizeof(double) * (size_t)(R > VR ? R : VR));
  for (int pass = 0; pass < 3; pass++) {
    const long cnt = pass < 2 ? run.k : nfront;
    for (long i = 0; i < cnt; i++) {
      const uint64_t code = pass == 0   ? run.st.code[run.top_mean[i]]
                            : pass == 1 ? run.st.code[run.top_p10[i]]
                                        : sel.code[front[i]];
      const long s = store_find(&run.st, code);
      alloc_decode(code, A, g->coins, p);
      fin_add(fin, &nf, A, p, run.st.mean[s], run.st.p10[s]);
    }
  }
  free(near);
  free(nlist);
  free(nm);
  free(np10);
  store_free(&sel);
  long dummy = 0;
  for (int t = 1; t <= 2; t++) {
    const int *q = t == 1 ? (o->have_my ? o->my : NULL) : (o->have_best ? o->best : NULL);
    if (!q) continue;
    const long s = ensure_eval(cf, &rs, &run.st, q, scratch, &dummy);
    fin[fin_add(fin, &nf, A, q, run.st.mean[s], run.st.p10[s])].tag = t;
  }
  OMP(omp parallel) {
    double *scr = xmalloc(sizeof(double) * (size_t)VR);
    OMP(omp for schedule(dynamic, 1))
    for (int i = 0; i < nf; i++) {
      eval_portfolio(&ss, g, g->scoring, fin[i].p, 0, scr, &fin[i].sel, NULL, NULL);
      fin[i].rsum = xcalloc((size_t)NM, sizeof(double));
      fin[i].rn = xcalloc((size_t)NM, sizeof(long));
      eval_portfolio(&vs, g, g->scoring, fin[i].p, 1, scr, &fin[i].v, fin[i].rsum, fin[i].rn);
    }
    free(scr);
  }
  printf("  rescore  %d finalists on %d selection rooms and %d report rooms  (%.1fs)\n", nf, VR, VR,
         wall_seconds() - tv);
  printf("  total    %ld portfolios evaluated  (%.1fs)\n\n", run.st.n, wall_seconds() - t0);

  int *ord = xmalloc(sizeof(int) * (size_t)nf);
  for (int i = 0; i < nf; i++) ord[i] = i;
  FIN_SORT = fin;
  printf("Top %d by MEAN score (ranked on the selection rooms; numbers right of | are report rooms)\n", K);
  qsort(ord, (size_t)nf, sizeof *ord, fin_cmp_mean);
  print_finalists(g, fin, ord, K, nf, 0);
  const int best_mean = ord[0];
  if (nf > 1) {
    double d, se;
    paired_diff(&vs, g, fin[ord[0]].p, fin[ord[1]].p, &d, &se);
    printf("  #1 vs #2 on the report rooms: %+.3f points, paired se %.3f%s\n", d, se,
           fabs(d) < 2 * se ? "  -> not a real difference" : "");
  }
  printf("\nTop %d by 10th-PERCENTILE score (the bad-day score: 9 rooms in 10 do better)\n", K);
  qsort(ord, (size_t)nf, sizeof *ord, fin_cmp_p10);
  print_finalists(g, fin, ord, K, nf, 1);
  const int best_p10 = ord[0];

  printf("\nTrade-off: the Pareto front on the selection rooms -- every portfolio that no other has beaten\n"
         "on both mean and p10. Candidates: the %ld evaluated portfolios within %.0f points of the\n"
         "search-room frontier (which itself has %ld). %ld of them are on the selection-room frontier:\n",
         nnear, EPS, nsfront, nfront);
  printf("  %-15s %15s | %15s\n", "allocation", "selection rooms", "report rooms");
  printf("  %-15s %7s %7s | %7s %7s\n", "", "mean", "p10", "mean", "p10");
  qsort(ord, (size_t)nf, sizeof *ord, fin_cmp_mean);
  double best_p10_so_far = -HUGE_VAL;
  for (int i = 0; i < nf; i++) {
    const Finalist *x = &fin[ord[i]];
    if (x->sel.p10 > best_p10_so_far) {
      best_p10_so_far = x->sel.p10;
      printf("  %-15s %7.1f %7.1f | %7.1f %7.1f\n", alloc_str(x->p, A, b1, sizeof b1), x->sel.mean,
             x->sel.p10, x->v.mean, x->v.p10);
    }
  }

  int nref = 0;
  for (int i = 0; i < nf; i++) nref += fin[i].tag != 0;
  if (nref) {
    printf("\nReference portfolios on the same %d report rooms\n", VR);
    print_pstat_header();
    for (int t = 1; t <= 2; t++)
      for (int i = 0; i < nf; i++)
        if (fin[i].tag == t)
          print_pstat_row(t == 1 ? "your plan" : "ex-post best", fin[i].p, A, &fin[i].v, g->scoring);
  }
  if (o->have_my) {
    const long s = store_find(&run.st, alloc_code(o->my, A, g->coins));
    long better = 0;
    for (long i = 0; i < run.st.n; i++) better += run.st.mean[i] > run.st.mean[s];
    printf("\nYour plan %s: mean %.1f on the search rooms; %ld of the %ld portfolios evaluated do "
           "better (best: %.1f)\n",
           alloc_str(o->my, A, b1, sizeof b1), run.st.mean[s], better, run.st.n,
           run.st.mean[run.top_mean[0]]);
    for (int w = 0; w < 2; w++) {
      const Finalist *x = &fin[w ? best_p10 : best_mean];
      double d, se;
      paired_diff(&vs, g, x->p, o->my, &d, &se);
      printf("  best by %-4s %-15s vs your plan: %+.1f points (paired se %.2f, report rooms)\n",
             w ? "p10" : "mean", alloc_str(x->p, A, b2, sizeof b2), d, se);
    }
  }

  for (int which = 0; which < 2; which++) {
    const Finalist *x = &fin[which ? best_p10 : best_mean];
    if (which && best_p10 == best_mean) break;
    printf("\nBest by %s: %s  (report rooms: mean %.1f, p10 %.1f)\n", which ? "p10" : "mean",
           alloc_str(x->p, A, b1, sizeof b1), x->v.mean, x->v.p10);
    built_for(g, x->p, x->rsum, x->rn, VR, x->v.mean);
    printf("  consistency:\n");
    consistency_check(&vs, g, x->p, 1);
  }
  printf("\nCliffs that decide the day (report rooms)\n");
  report_coin_flips(cf, &vs);

  for (int i = 0; i < nf; i++) {
    free(fin[i].rsum);
    free(fin[i].rn);
  }
  free(fin);
  free(front);
  free(ord);
  free(scratch);
  store_free(&run.st);
  roomset_free(&rs);
  roomset_free(&ss);
  roomset_free(&vs);
  return 0;
}

/* ----------------------------------------------------------- sensitivity */

static void set_group_share(Crowd *c, const char *name, double x) {
  const int g = find_group(c, name);
  if (g < 0) die("no group called '%s' in the config", name);
  if (x < 0 || x >= 1) die("a group share must be in [0, 1)");
  double total = 0, others = 0;
  for (int k = 0; k < c->G; k++) total += c->gmean[k];
  for (int k = 0; k < c->G; k++)
    if (k != g) others += c->gmean[k] / total;
  for (int k = 0; k < c->G; k++) c->gmean[k] = k == g ? x : (c->gmean[k] / total) * (1 - x) / others;
}

static int mode_sensitivity(const Config *cf, const Opts *op) {
  const Game *g = &cf->g;
  const int A = g->A;
  const int R = op->rooms > 0 ? op->rooms : 1000, step = op->step > 0 ? op->step : 2;
  /* group: change that group's mean share; conc: multiply both Dirichlet
   * concentrations (how much the crowd mix varies from room to room);
   * conc < 0: no variation at all, every room has the average crowd mix */
  static const struct {
    const char *label, *group;
    double share, conc;
  } SC[] = {
      {"baseline", NULL, 0, 0},         {"all-in  5%", "allin", 0.05, 0}, {"all-in 10%", "allin", 0.10, 0},
      {"all-in 20%", "allin", 0.20, 0}, {"AI     40%", "ai", 0.40, 0},    {"AI     60%", "ai", 0.60, 0},
      {"AI     80%", "ai", 0.80, 0},    {"conc  x1/4", NULL, 0, 0.25},    {"conc  x1/2", NULL, 0, 0.5},
      {"conc    x2", NULL, 0, 2},       {"conc    x4", NULL, 0, 4},       {"fixed mix", NULL, 0, -1}};
  enum { NS = (int)(sizeof SC / sizeof SC[0]) };
  char b1[64], b2[64], flips[NS][400];
  unsigned omask = 0;
  const int have_obs = cf->o.have_share;
  if (have_obs) omask = observed_mask(cf, NULL);
  for (int s = 0; s < NS; s++) flips[s][0] = 0;
  printf("SENSITIVITY: re-optimise under different crowd assumptions\n");
  printf("  all-in / AI rows: that group's mean share (the other groups rescaled to fit)\n");
  printf("  conc rows: both Dirichlet concentrations scaled -- same average crowd, more or less\n"
         "  room-to-room variation. Monte Carlo standard errors only measure noise WITHIN one model;\n"
         "  these rows show how much the model choice itself moves the answer.\n");
  printf("%d rooms per scenario (the same random streams in every scenario), coarse step %d + refine "
         "+ polish;\nwinners re-scored on %d fresh rooms\n",
         R, step, R);
  print_asset_order(g);
  printf("\n%-11s", "scenario");
  for (int f = 0; f < g->F; f++) printf(" %9.9s", g->cliff[f].label);
  if (have_obs) printf(" %6s", "real");
  printf("  | %-15s %5s %5s | %-15s %5s %5s\n", "best by mean", "mean", "p10", "best by p10", "p10", "mean");
  const double t0 = wall_seconds();
  for (int s = 0; s < NS; s++) {
    Config *c2 = xmalloc(sizeof *c2);
    *c2 = *cf; /* shallow copy: the multiplier table is shared, read-only */
    if (SC[s].group) {
      if (find_group(&c2->c, SC[s].group) < 0) {
        printf("%-11s (no '%s' group in this config)\n", SC[s].label, SC[s].group);
        free(c2);
        continue;
      }
      set_group_share(&c2->c, SC[s].group, SC[s].share);
    }
    if (SC[s].conc > 0) {
      c2->c.conc_groups *= SC[s].conc;
      c2->c.conc_within *= SC[s].conc;
    } else if (SC[s].conc < 0) { /* the same average crowd in every room */
      c2->c.conc_groups = c2->c.conc_within = 0;
    }
    RoomSet rs = roomset_build(c2, NULL, R, g->n, op->seed, STREAM_SENS);
    OptRun run;
    optimise_core(c2, &rs, step, 1, op->centres, &run, 0);
    RoomSet vs = roomset_build(c2, NULL, R, g->n, op->seed, STREAM_SENS_VALID);
    int pm[MAXA], pp[MAXA];
    alloc_decode(run.st.code[run.top_mean[0]], A, g->coins, pm);
    alloc_decode(run.st.code[run.top_p10[0]], A, g->coins, pp);
    double *scr = xmalloc(sizeof(double) * (size_t)R);
    PStat sm, sp;
    eval_portfolio(&vs, g, g->scoring, pm, 1, scr, &sm, NULL, NULL);
    eval_portfolio(&vs, g, g->scoring, pp, 1, scr, &sp, NULL, NULL);
    printf("%-11s", SC[s].label);
    for (int f = 0; f < g->F; f++) {
      long on = 0;
      for (int r = 0; r < R; r++) on += (vs.room[r].full_mask >> f) & 1u;
      printf(" %9.2f", (double)on / R);
    }
    if (have_obs) {
      long hit = 0;
      for (int r = 0; r < R; r++) hit += vs.room[r].full_mask == omask;
      printf(" %6.3f", (double)hit / R);
    }
    printf("  | %-15s %5.1f %5.1f | %-15s %5.1f %5.1f\n", alloc_str(pm, A, b1, sizeof b1), sm.mean, sm.p10,
           alloc_str(pp, A, b2, sizeof b2), sp.p10, sp.mean);
    /* coin-flip cliffs for this scenario: crossed in 20-80% of rooms */
    size_t k = 0;
    for (int f = 0; f < g->F; f++) {
      long on = 0;
      for (int r = 0; r < R; r++) on += (vs.room[r].full_mask >> f) & 1u;
      if (is_coin_flip((double)on / R) && k < sizeof flips[s]) {
        const int w = snprintf(flips[s] + k, sizeof flips[s] - k, "%s%s (P = %.2f)", k ? ", " : "",
                               g->cliff[f].label, (double)on / R);
        if (w > 0) k += (size_t)w;
      }
    }
    free(scr);
    store_free(&run.st);
    roomset_free(&rs);
    roomset_free(&vs);
    free(c2);
  }
  printf("(cliff columns: P(crossed) in a room of crowd players%s)   %.1fs\n",
         have_obs ? "; real: P(the regime that actually happened)" : "", wall_seconds() - t0);
  printf("\nCoin flips (cliffs crossed in 20-80%% of rooms)\n");
  for (int s = 0; s < NS; s++) printf("  %-11s %s\n", SC[s].label, flips[s][0] ? flips[s] : "none");
  return 0;
}

/* ================================================================= 10 TESTS */

static int T_run, T_fail;
#define CHECK(cond, ...)                                                                                     \
  do {                                                                                                       \
    T_run++;                                                                                                 \
    const int ok_ = (cond);                                                                                  \
    T_fail += !ok_;                                                                                          \
    printf(ok_ ? "  ok    " : "  FAIL  (line %d) ", __LINE__);                                               \
    printf(__VA_ARGS__);                                                                                     \
    printf("\n");                                                                                            \
  } while (0)

static int cliff_by_label(const Game *g, const char *label) {
  for (int f = 0; f < g->F; f++)
    if (!strcmp(g->cliff[f].label, label)) return f;
  return -1;
}

static int run_tests(void) {
  printf("crowdsim unit tests\n");
  Config *cf = xmalloc(sizeof *cf);
  config_load(cf, NULL);
  const Game *g = &cf->g;
  const int A = g->A;
  const int melt = cliff_by_label(g, "melt"), toy = cliff_by_label(g, "toy_crowd");
  const int ins = cliff_by_label(g, "ins_crowd"), stam = cliff_by_label(g, "stampede");

  /* RNG */
  {
    Rng r = {{1, 2, 3, 4}, 0.0, 0};
    const uint64_t a = rng_u64(&r), b = rng_u64(&r), c = rng_u64(&r);
    CHECK(a == 11520ULL && b == 0ULL && c == 1509978240ULL, "xoshiro256** reference outputs: %llu %llu %llu",
          (unsigned long long)a, (unsigned long long)b, (unsigned long long)c);
    Rng r1, r2;
    rng_init(&r1, 7, 1, 99);
    rng_init(&r2, 7, 1, 99);
    int same = 1;
    for (int i = 0; i < 100; i++) same &= rng_u64(&r1) == rng_u64(&r2);
    CHECK(same, "same (seed, stream, index) gives the same stream");
    rng_init(&r1, 7, 1, 99);
    rng_init(&r2, 7, 1, 100);
    CHECK(rng_u64(&r1) != rng_u64(&r2), "neighbouring indices give different streams");
  }
  /* config */
  CHECK(A == 5 && g->F == 4 && g->nrule == 5 && g->coins == 100 && g->n == 470,
        "Day 6 config: A=%d F=%d rules=%d coins=%d n=%d", A, g->F, g->nrule, g->coins, g->n);
  CHECK(melt >= 0 && toy >= 0 && ins >= 0 && stam >= 0, "cliff labels found");
  CHECK(cf->c.NA == 14 * 2 + 5 + 8 && cf->c.G == 4, "archetypes: %d, groups: %d", cf->c.NA, cf->c.G);
  CHECK(g->vstep == 5000 && g->vtab == 1001, "value grid: step %lld, %d values", (long long)g->vstep,
        g->vtab);

  /* section 2 replay: exact values */
  {
    unsigned amb;
    const unsigned m = observed_mask(cf, &amb);
    CHECK(m == ((1u << melt) | (1u << toy) | (1u << ins)) && amb == 0,
          "Day 6 regime = melt+toy_crowd+ins_crowd");
    const int mult_ok = g->mult[m][0] == 15000 && g->mult[m][1] == 10000 && g->mult[m][2] == 5000 &&
                        g->mult[m][3] == 0 && g->mult[m][4] == 20000;
    CHECK(mult_ok, "Day 6 multipliers 1.5/1/0.5/0/2");
    const int my[5] = {53, 0, 42, 0, 5}, best[5] = {0, 0, 0, 0, 100};
    CHECK(value_of(g, my, m) == 1105000, "53/0/42/0/5 = 110.5 exactly (got %lld)",
          (long long)value_of(g, my, m));
    CHECK(value_of(g, best, m) == 2000000, "0/0/0/0/100 = 200 exactly");
  }
  /* exact thresholds: 20.0% does NOT melt, 25.0% does not overflow, ... */
  {
    const int64_t RT = 47000;
    CHECK(!cliff_on(&g->cliff[melt], 9400, RT), "Snowcoins at exactly 20.0%% do not melt");
    CHECK(cliff_on(&g->cliff[melt], 9401, RT), "Snowcoins at 20.002%% melt");
    CHECK(!cliff_on(&g->cliff[toy], 125, 500) && cliff_on(&g->cliff[toy], 126, 500),
          "Toy cliff exactly at 25%%");
    CHECK(!cliff_on(&g->cliff[ins], 75, 500) && cliff_on(&g->cliff[ins], 76, 500),
          "Insurance cliff exactly at 15%%");
    CHECK(!cliff_on(&g->cliff[stam], 200, 500) && cliff_on(&g->cliff[stam], 201, 500),
          "Reindeer cliff exactly at 40%%");
    const int64_t tot[5] = {100, 0, 125, 100, 175}; /* Snow exactly 20%, Toy 25%, Ins 35% */
    const unsigned m = regime_of(g, tot, 500);
    CHECK(m == (1u << ins), "regime at exactly 20%% Snow / 25%% Toy has only ins_crowd");
    CHECK(g->mult[m][3] == 50000 && g->mult[m][4] == 0 && g->mult[m][2] == 30000,
          "no melt: Snowcoins pay 5x, Insurance 0x, Toy 3x");
    const unsigned melted = (1u << melt);
    CHECK(g->mult[melted][4] == 40000 && g->mult[melted | (1u << ins)][4] == 20000,
          "Insurance pays 4x after a melt, 2x if also over 15%%");
  }
  /* ties count half */
  {
    Game *gm = &cf->g;
    Room rm;
    memset(&rm, 0, sizeof rm);
    int64_t v3[3] = {1000000, 1105000, 1105000};
    rm.vals = v3;
    const LoHi lh = room_lohi(&rm, gm, 3, 0, 1105000);
    CHECK(lh.lo == 1 && lh.hi == 3, "binary search: 1 below, 2 tied");
    CHECK(fabs(score_from(SC_RANK, &rm, 3, 0, 1105000, lh) - 100.0 * 2.0 / 3.0) < 1e-12,
          "tie counts half: 66.67");
    int64_t *v = xmalloc(sizeof(int64_t) * 469);
    for (int i = 0; i < 469; i++) v[i] = i < 452 ? 1000000 : 2000000; /* 17 others tie at 200 */
    rm.vals = v;
    const LoHi l2 = room_lohi(&rm, gm, 469, 0, 2000000);
    CHECK(fabs(score_from(SC_RANK, &rm, 469, 0, 2000000, l2) - 100.0 * (452 + 8.5) / 469) < 1e-9,
          "18-way tie at the top scores 98.19");
    free(v);
    int64_t v4[3] = {1000000, 1500000, 2000000};
    rm.vals = v4;
    const LoHi a = room_lohi(&rm, gm, 3, 0, 2000000), b = room_lohi(&rm, gm, 3, 0, 1000000),
               c = room_lohi(&rm, gm, 3, 0, 1500000);
    CHECK(score_from(SC_RELATIVE, &rm, 3, 0, 2000000, a) == 100.0 &&
              score_from(SC_RELATIVE, &rm, 3, 0, 1000000, b) == 0.0 &&
              score_from(SC_RELATIVE, &rm, 3, 0, 1500000, c) == 50.0,
          "relative scoring: best 100, worst 0, median 50");
  }
  /* decoding the published rank and score */
  {
    int t[4];
    const int k = rank_ties(470, 190, 59.5, 0.05, t, 4);
    CHECK(k == 1 && t[0] == 2, "rank 190/470 with 59.5 points = exactly 2 ties (got %d solutions)", k);
  }
  /* rounding, jitter, samplers */
  {
    Rng r;
    rng_init(&r, 1, 2, 3);
    int ok = 1, keep0 = 1, sum100 = 1;
    for (int it = 0; it < 100000; it++) {
      double x[5];
      int out[5], s = 0;
      for (int a = 0; a < 5; a++) x[a] = rng_unif(&r) < 0.3 ? 0.0 : 100.0 * rng_unif(&r);
      if (x[0] + x[1] + x[2] + x[3] + x[4] <= 0) continue;
      round_to_total(x, 5, 100, out);
      for (int a = 0; a < 5; a++) {
        s += out[a];
        ok &= out[a] >= 0;
        keep0 &= x[a] > 0 || out[a] == 0;
      }
      ok &= s == 100;
    }
    CHECK(ok && keep0, "largest-remainder rounding: sums to 100, never negative, zeros stay zero");
    const Arch *ar = NULL;
    for (int k = 0; k < cf->c.NA; k++)
      if (!strcmp(cf->c.arch[k].name, "chatgpt_1p~")) ar = &cf->c.arch[k];
    CHECK(ar != NULL, "tweaked archetype exists");
    for (int it = 0; ar && it < 20000; it++) {
      int out[5];
      arch_draw(ar, 5, 100, &r, out);
      keep0 &= out[0] == 0 && out[1] == 0;
      sum100 &= out[0] + out[1] + out[2] + out[3] + out[4] == 100;
    }
    CHECK(keep0 && sum100, "jitter of 0/0/16/42/42 keeps Candy and Reindeer at 0 and sums to 100");
    const double shapes[3] = {0.3, 1.0, 4.5};
    for (int s = 0; s < 3; s++) {
      double m = 0;
      const int N = 200000;
      for (int i = 0; i < N; i++) m += rng_gamma(&r, shapes[s]);
      m /= N;
      CHECK(fabs(m / shapes[s] - 1) < 0.02, "Gamma(%.1f) mean %.4f", shapes[s], m);
    }
    const double al[3] = {2, 3, 5};
    double mm[3] = {0, 0, 0}, p[3];
    for (int i = 0; i < 100000; i++) {
      rng_dirichlet(&r, al, 3, p);
      for (int j = 0; j < 3; j++) mm[j] += p[j] / 100000;
    }
    CHECK(fabs(mm[0] - 0.2) < 0.005 && fabs(mm[1] - 0.3) < 0.005 && fabs(mm[2] - 0.5) < 0.005,
          "Dirichlet(2,3,5) means %.3f %.3f %.3f", mm[0], mm[1], mm[2]);
    int out[5], s = 0;
    const double pp[5] = {0.1, 0, 0.4, 0.2, 0.3};
    rng_multinomial(&r, 100, pp, 5, out);
    for (int a = 0; a < 5; a++) s += out[a];
    CHECK(s == 100 && out[1] == 0, "multinomial: 100 coins, none in a zero-probability asset");
  }
  /* the simplex: every integer split, corners included */
  {
    int *list;
    const long n5 = simplex_enumerate(5, 100, 5, &list);
    uint64_t *codes = xmalloc(sizeof(uint64_t) * (size_t)n5);
    int ok = 1, corners = 0;
    for (long i = 0; i < n5; i++) {
      int s = 0;
      for (int a = 0; a < 5; a++) {
        s += list[i * 5 + a];
        corners += list[i * 5 + a] == 100;
      }
      ok &= s == 100;
      codes[i] = alloc_code(list + i * 5, 5, 100);
    }
    qsort(codes, (size_t)n5, sizeof *codes, cmp_u64);
    for (long i = 1; i < n5; i++) ok &= codes[i] != codes[i - 1];
    CHECK(n5 == 10626 && ok && corners == 5, "step 5: 10626 distinct splits incl. 5 all-in corners");
    free(list);
    free(codes);
    const long n2 = simplex_enumerate(5, 100, 2, &list);
    free(list);
    CHECK(n2 == 316251 && binom_l(104, 4) == 4598126, "step 2: 316251 splits; step 1: 4598126");
    int p[5] = {53, 0, 42, 0, 5}, q[5];
    alloc_decode(alloc_code(p, 5, 100), 5, 100, q);
    CHECK(!memcmp(p, q, sizeof p), "allocation code round trip");
  }
  /* your own coins can flip a cliff */
  {
    const int n = 470;
    int *al = xcalloc((size_t)n * 5, sizeof(int));
    for (int i = 0; i < n - 1; i++) al[i * 5] = 100;                 /* all Candy ...      */
    for (int i = 0; i < 93; i++) al[i * 5] = 0, al[i * 5 + 3] = 100; /* 93 x all Snow      */
    al[93 * 5] = 50, al[93 * 5 + 3] = 50;                            /* + 50 = 9350 Snow   */
    al[(n - 1) * 5] = 100;
    Room rm;
    room_finish(&rm, g, n, al);
    int found = -1;
    for (int j = 0; j < rm.ns; j++)
      if (rm.sw_cliff[j] == melt) found = rm.sw_k[j];
    CHECK(found == 51, "others hold 9350 Snow: your 51st Snowcoin melts the room (k = %d)", found);
    unsigned m50, m51;
    const int p50[5] = {50, 0, 0, 50, 0}, p51[5] = {49, 0, 0, 51, 0};
    room_block(&rm, g, p50, &m50);
    room_block(&rm, g, p51, &m51);
    CHECK(!((m50 >> melt) & 1u) && ((m51 >> melt) & 1u), "50 Snow keeps it frozen, 51 melts it");
    /* the rank table and the binary search agree everywhere */
    int agree = 1;
    for (int b = 0; b < (1 << rm.ns); b++)
      for (int j = 0; j < g->vtab; j++) {
        const int64_t v = (int64_t)j * g->vstep;
        const LoHi t = room_lohi(&rm, g, n - 1, b, v);
        const int64_t *arr = rm.vals + (size_t)b * (n - 1);
        agree &= t.lo == lower_bound_i64(arr, n - 1, v) && t.hi == upper_bound_i64(arr, n - 1, v);
      }
    CHECK(rm.tab != NULL && agree, "rank table == binary search for all %d values", g->vtab);
    free(rm.vals);
    free(rm.tab);
    free(al);
  }
  /* reallocation check, on real rooms (your own coins included) */
  {
    const int n = 470, R = 100;
    RoomSet rs = {R, n, n - 1, xcalloc((size_t)R, sizeof(Room))};
    int *al = xcalloc((size_t)n * 5, sizeof(int));
    for (int r = 0; r < R; r++) { /* 95 rooms melt (+Toy and Insurance crowded), 5 rooms do not */
      const int nsnow = r < 95 ? 95 : 50;
      for (int i = 0; i < n; i++) {
        int *x = al + (size_t)i * 5;
        memset(x, 0, sizeof(int) * 5);
        if (i < nsnow)
          x[3] = 100;
        else if (i < nsnow + 80)
          x[4] = 100;
        else if (i < nsnow + 200)
          x[2] = 100;
        else
          x[0] = 100;
      }
      room_finish(&rs.room[r], g, n, al);
    }
    const int my[5] = {53, 0, 42, 0, 5}, ins[5] = {0, 0, 0, 0, 100};
    CHECK(consistency_check(&rs, g, my, 0) >= 1,
          "warns about 53 Candy when 95%% of rooms melt with Insurance > 15%%");
    CHECK(consistency_check(&rs, g, ins, 0) == 0, "no warning for 100 Insurance in the same rooms");
    double d, se;
    paired_diff(&rs, g, my, my, &d, &se);
    CHECK(d == 0.0 && se == 0.0, "paired difference of a portfolio with itself is exactly 0");
    roomset_free(&rs);
    free(al);
  }
  /* ... and it sees cliffs that the move itself crosses */
  {
    static const char *TINY = "[game]\nname tiny\ncoins 10\nplayers 2\nscoring value\n"
                              "asset Gold 3\nasset Rocket 10\nrule Rocket = 0.4 if Rocket > 50\n"
                              "[crowd]\ngroup g 1\narch a g 1 exact 0/10\n";
    Config *t = xmalloc(sizeof *t);
    config_parse(t, TINY, "tiny test game");
    int al[4] = {0, 10, 0, 10}; /* the other player: 10 Rocket = exactly 50%, not above */
    Room rm;
    room_finish(&rm, &t->g, 2, al);
    RoomSet rs = {1, 2, 1, &rm};
    const int gold[2] = {10, 0}, rocket[2] = {0, 10};
    int64_t v1, v2;
    score_in_room(&rs, &t->g, 0, gold, &v1);
    score_in_room(&rs, &t->g, 0, rocket, &v2);
    CHECK(v1 == 30 * MSCALE && v2 == 4 * MSCALE, "moving 10 Gold into Rocket tips Rocket over 50%%: 30 -> 4");
    CHECK(consistency_check(&rs, &t->g, gold, 0) == 0, "so the check does NOT recommend that move");
    free(rm.vals);
    free(rm.tab);
    free(t->g.mult);
    free(t);
  }
  /* ... and it weighs the SIZE of gains and losses, not only how often */
  {
    static const char *RARE = "[game]\nname rare loss\ncoins 10\nplayers 2\nscoring value\n"
                              "asset Safe 1\nasset Risky 1.04\nasset Flag 1\nrule Risky = 0 if Flag > 25\n"
                              "[crowd]\ngroup g 1\narch a g 1 exact 10/0/0\n";
    Config *t = xmalloc(sizeof *t);
    config_parse(t, RARE, "rare-loss test game");
    RoomSet rs = {100, 2, 1, xcalloc(100, sizeof(Room))};
    for (int r = 0; r < 100; r++) { /* in 5 rooms the other player crowds Flag and Risky pays 0 */
      int al[6] = {10, 0, 0, 10, 0, 0};
      if (r >= 95) al[0] = 0, al[2] = 10;
      room_finish(&rs.room[r], &t->g, 2, al);
    }
    const int safe[3] = {10, 0, 0};
    CHECK(consistency_check(&rs, &t->g, safe, 0) == 0,
          "no warning for a move that pays more in 95%% of rooms but lowers the average (10.0 -> 9.88)");
    roomset_free(&rs);
    free(t->g.mult);
    free(t);
  }
  /* coin flips are decided by the crossing probability, not the distance */
  CHECK(is_coin_flip(0.54) && is_coin_flip(0.2) && !is_coin_flip(1.0) && !is_coin_flip(0.05),
        "coin flip = crossed in 20-80%% of rooms (a certain 26%% vs 25%% is not one)");
  /* the frontier: nothing beats a frontier point on both mean and p10 */
  {
    Store st;
    store_init(&st, 16);
    const double pts[6][2] = {{72, 5}, {70, 15}, {64, 47}, {62, 56}, {60, 50}, {71, 4}};
    for (int i = 0; i < 6; i++) store_add(&st, (uint64_t)i, pts[i][0], pts[i][1]);
    long *fr;
    const long k = store_frontier(&st, &fr);
    CHECK(k == 4 && fr[0] == 0 && fr[1] == 1 && fr[2] == 2 && fr[3] == 3,
          "frontier keeps 72/5, 70/15, 64/47, 62/56 and drops the dominated 71/4 and 60/50");
    free(fr);
    const long k2 = store_near_frontier(&st, 2.0, &fr);
    CHECK(k2 == 5, "within 2 points of the frontier: also 71/4 (only 1 point behind 72/5), not 60/50");
    free(fr);
    store_free(&st);
  }
  /* reproducibility: same seed -> same rooms */
  {
    RoomSet a = roomset_build(cf, NULL, 50, 470, 42, STREAM_PRIOR),
            b = roomset_build(cf, NULL, 50, 470, 42, STREAM_PRIOR);
    int same = 1;
    for (int r = 0; r < 50; r++) same &= !memcmp(a.room[r].tot, b.room[r].tot, sizeof a.room[r].tot);
    CHECK(same, "rooms are reproducible from the seed");
    roomset_free(&a);
    roomset_free(&b);
  }
  printf("\n%s: %d of %d checks passed\n", T_fail ? "TESTS FAILED" : "ALL TESTS PASSED", T_run - T_fail,
         T_run);
  free(cf->g.mult);
  free(cf);
  return T_fail ? 1 : 0;
}

/* ================================================================== 11 MAIN */

static void usage(void) {
  puts("usage: crowdsim [--mode MODE] [options]\n"
       "\n"
       "modes\n"
       "  replay        recompute the published day and check it          (needs [observed])\n"
       "  prior         forecast before the reveal: regimes, shares, portfolio scores\n"
       "  calibrate     ABC: which crowd mixes reproduce what happened     (needs [observed])\n"
       "  optimise      search every integer allocation for the best mean / p10 score\n"
       "  sensitivity   re-optimise with all-in share 5/10/20% and AI share 40/60/80%\n"
       "  test          unit tests\n"
       "\n"
       "options\n"
       "  --config FILE          game + crowd + observed (default: the built-in Day 6 config)\n"
       "  --rooms R              simulated rooms (default: prior 4000, optimise 1500, sensitivity 1000)\n"
       "  --n N                  players per room (default: from the config)\n"
       "  --seed S               random seed (default 20261206)\n"
       "  --step K               coarse grid step for optimise / sensitivity (default 2)\n"
       "  --portfolio C/R/T/S/I  portfolio to report in prior mode (repeatable)\n"
       "  --scoring rank|value|relative\n"
       "  --top K                rows in the top-K tables (default 15)\n"
       "  --centres K            refine around the top K of the coarse pass (default 30)\n"
       "  --val-rooms R          selection rooms and report rooms for optimise (default 4000 each)\n"
       "  --abc-draws D          crowd mixes drawn by calibrate (default 400000)\n"
       "  --abc-dupes 0|1        also require no unlisted answer above others_max + 2 (default 0)\n"
       "  --abc-rank 0|1         also require your value to rank within n/20 of your real rank (default 0)\n"
       "  --abc-tol X            share tolerance in points (default 1.5)\n"
       "  --abc-regime 0|1       also require the observed regime (default 1)\n"
       "  --save FILE            calibrate: write the accepted crowd mixes\n"
       "  --posterior FILE       prior / optimise: draw crowds from saved accepted mixes\n"
       "  --allin-share X        override the all-in group's prior mean share\n"
       "  --ai-share X           override the AI group's prior mean share\n"
       "  --threads T            OpenMP threads (default: all cores)\n"
       "  --dump-config          print the built-in Day 6 config and exit");
}

static int arg_val(int argc, char **argv, int *i, const char *name, const char **val) {
  const size_t L = strlen(name);
  if (strncmp(argv[*i], name, L)) return 0;
  if (argv[*i][L] == '=') {
    *val = argv[*i] + L + 1;
    return 1;
  }
  if (argv[*i][L]) return 0;
  if (*i + 1 >= argc) die("%s needs a value", name);
  *val = argv[++*i];
  return 1;
}

int main(int argc, char **argv) {
  Opts op;
  memset(&op, 0, sizeof op);
  op.mode = M_PRIOR;
  op.seed = 20261206ULL;
  op.top = 15;
  op.centres = 30;
  op.abc_draws = 400000;
  op.abc_tol = 1.5;
  op.abc_count_z = 2.0;
  op.prescreen_z = 5.0;
  op.abc_regime = 1;
  op.dup_slack = 2;
  op.scoring = -1;
  op.allin_share = op.ai_share = -1;
  int dump = 0;
  for (int i = 1; i < argc; i++) {
    const char *v;
    if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
      usage();
      return 0;
    } else if (!strcmp(argv[i], "--dump-config")) {
      dump = 1;
    } else if (arg_val(argc, argv, &i, "--mode", &v)) {
      if (is(v, "replay"))
        op.mode = M_REPLAY;
      else if (is(v, "prior"))
        op.mode = M_PRIOR;
      else if (is(v, "calibrate"))
        op.mode = M_CALIBRATE;
      else if (is(v, "optimise") || is(v, "optimize"))
        op.mode = M_OPTIMISE;
      else if (is(v, "sensitivity"))
        op.mode = M_SENSITIVITY;
      else if (is(v, "test"))
        op.mode = M_TEST;
      else
        die("unknown mode '%s' (replay, prior, calibrate, optimise, sensitivity, test)", v);
    } else if (arg_val(argc, argv, &i, "--config", &v))
      op.config = v;
    else if (arg_val(argc, argv, &i, "--rooms", &v))
      op.rooms = (int)parse_long(v, 10, 10000000, "--rooms", "rooms");
    else if (arg_val(argc, argv, &i, "--val-rooms", &v))
      op.val_rooms = (int)parse_long(v, 10, 10000000, "--val-rooms", "rooms");
    else if (arg_val(argc, argv, &i, "--n", &v))
      op.n = (int)parse_long(v, 2, 10000000, "--n", "players");
    else if (arg_val(argc, argv, &i, "--seed", &v))
      op.seed = (uint64_t)strtoull(v, NULL, 10);
    else if (arg_val(argc, argv, &i, "--step", &v))
      op.step = (int)parse_long(v, 1, 1000, "--step", "step");
    else if (arg_val(argc, argv, &i, "--top", &v))
      op.top = (int)parse_long(v, 1, MAXTOP, "--top", "top");
    else if (arg_val(argc, argv, &i, "--centres", &v) || arg_val(argc, argv, &i, "--centers", &v))
      op.centres = (int)parse_long(v, 1, MAXTOP, "--centres", "centres");
    else if (arg_val(argc, argv, &i, "--threads", &v))
      op.threads = (int)parse_long(v, 1, 1024, "--threads", "threads");
    else if (arg_val(argc, argv, &i, "--abc-draws", &v))
      op.abc_draws = parse_long(v, 1, 2000000000L, "--abc-draws", "draws");
    else if (arg_val(argc, argv, &i, "--abc-dupes", &v))
      op.abc_dupes = (int)parse_long(v, 0, 1, "--abc-dupes", "flag");
    else if (arg_val(argc, argv, &i, "--abc-rank", &v))
      op.abc_rank = (int)parse_long(v, 0, 1, "--abc-rank", "flag");
    else if (arg_val(argc, argv, &i, "--abc-tol", &v))
      op.abc_tol = parse_double(v, "--abc-tol", "tolerance");
    else if (arg_val(argc, argv, &i, "--abc-regime", &v))
      op.abc_regime = (int)parse_long(v, 0, 1, "--abc-regime", "flag");
    else if (arg_val(argc, argv, &i, "--save", &v))
      op.save = v;
    else if (arg_val(argc, argv, &i, "--posterior", &v))
      op.posterior = v;
    else if (arg_val(argc, argv, &i, "--allin-share", &v))
      op.allin_share = parse_double(v, "--allin-share", "share");
    else if (arg_val(argc, argv, &i, "--ai-share", &v))
      op.ai_share = parse_double(v, "--ai-share", "share");
    else if (arg_val(argc, argv, &i, "--scoring", &v)) {
      if (is(v, "rank"))
        op.scoring = SC_RANK;
      else if (is(v, "value"))
        op.scoring = SC_VALUE;
      else if (is(v, "relative"))
        op.scoring = SC_RELATIVE;
      else
        die("--scoring must be rank, value or relative");
    } else if (arg_val(argc, argv, &i, "--portfolio", &v)) {
      if (op.nport >= MAXPORT) die("at most %d --portfolio options", MAXPORT);
      op.port_text[op.nport++] = v;
    } else {
      die("unknown option '%s' (try --help)", argv[i]);
    }
  }
  if (dump) {
    for (int i = 0; DAY6_CONFIG[i]; i++) puts(DAY6_CONFIG[i]);
    return 0;
  }
#ifdef _OPENMP
  if (op.threads > 0) omp_set_num_threads(op.threads);
#endif
  if (op.mode == M_TEST) return run_tests();

  Config *cf = xmalloc(sizeof *cf);
  config_load(cf, op.config);
  if (op.n > 0) cf->g.n = op.n;
  if (op.scoring >= 0) cf->g.scoring = op.scoring;
  if (op.allin_share >= 0) set_group_share(&cf->c, "allin", op.allin_share);
  if (op.ai_share >= 0) set_group_share(&cf->c, "ai", op.ai_share);
  for (int i = 0; i < op.nport; i++) need_alloc(&cf->g, op.port_text[i], op.port[i], "--portfolio");
  Posterior post = {0, 0, NULL};
  if (op.posterior) posterior_load(op.posterior, cf, &post);

  printf("crowdsim | %s | %s | seed %llu | %d thread%s\n\n", cf->g.name, cf->source,
         (unsigned long long)op.seed, n_threads(), n_threads() > 1 ? "s" : "");
  const double t0 = wall_seconds();
  int rc = 0;
  switch (op.mode) {
  case M_REPLAY: rc = mode_replay(cf); break;
  case M_PRIOR: rc = mode_prior(cf, &op, op.posterior ? &post : NULL); break;
  case M_CALIBRATE: rc = mode_calibrate(cf, &op); break;
  case M_OPTIMISE: rc = mode_optimise(cf, &op, op.posterior ? &post : NULL); break;
  case M_SENSITIVITY:
    if (op.posterior)
      printf("note: sensitivity changes the prior's group shares, so --posterior is ignored\n\n");
    rc = mode_sensitivity(cf, &op);
    break;
  default: break;
  }
  printf("\n[done in %.1fs]\n", wall_seconds() - t0);
  free(post.w);
  free(cf->g.mult);
  free(cf);
  return rc;
}
