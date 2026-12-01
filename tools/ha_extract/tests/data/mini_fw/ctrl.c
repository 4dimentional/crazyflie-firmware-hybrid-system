/* Small controller for field discovery (tests/test_discover.py, tests/test_names.py).
 * Mode fields are found from the branches; the test never names them. */
#include <stdbool.h>
#include <string.h>

typedef enum { mDisable = 0, mAbs, mVel } smode_t;
typedef struct { smode_t a; smode_t b; smode_t c; } modes_t;
typedef struct { float level; modes_t mode; bool body; float thrust; } sp_t;
typedef struct { modes_t mode; bool body; } shadow_t;   /* same field names, internal state */
typedef struct { float kp; bool enable; } gain_t;

static shadow_t shadow;
static gain_t gainA = { 2.0f, true };
static float out;

static void runPosition(void) { out = 1.0f; }
static void runVelocity(void) { out = 2.0f; }

static float gainStep(gain_t *g, float e)
{
  if (g->enable) {                     /* bool from an internal object: not a mode field */
    return g->kp * e;
  }
  return e;
}

static bool firstBytesChanged(const sp_t *sp)
{
  static modes_t prev2;
  bool ch = memcmp(&sp->mode, &prev2, 4) != 0;    /* only the first 4 bytes */
  prev2 = sp->mode;
  return ch;
}

static bool modeChanged(const sp_t *sp)
{
  static modes_t prev;
  bool ch = memcmp(&sp->mode, &prev, sizeof(prev)) != 0;
  prev = sp->mode;
  return ch;
}

void ctrl(const sp_t *sp, const sp_t *other, float e)
{
  bool usePosition = (sp->mode.a == mAbs);
  if (usePosition) {
    runPosition();
  } else {
    runVelocity();
  }
  if (other->mode.b == mVel) {         /* another input with the same field names */
    out = 3.0f;
  }
  if (shadow.mode.c == mAbs) {         /* internal state with the same field names */
    out = 4.0f;
  }
  if (shadow.body) {
    out = 5.0f;
  }
  if (sp->body) {
    out = gainStep(&gainA, e);
  }
  if (firstBytesChanged(sp)) {
    out = 0.5f;
  }
  if (sp->level > 1.0f) {              /* continuous input */
    out = 6.0f;
  }
  shadow.mode.c = mVel;
}

void ctrl2(const sp_t *sp)
{
  if (modeChanged(sp)) {
    out = 0.0f;
  }
  if (sp->mode.c == mVel) {
    out = 7.0f;
  }
}

static sp_t g_sp;
static sp_t g_other;

void task(void)
{
  g_sp.mode.a = mAbs;
  g_sp.body = true;
  g_other.mode.b = mVel;
  ctrl(&g_sp, &g_other, 1.0f);
  ctrl2(&g_sp);
}

typedef struct { smode_t m; float y; } outbox_t;

static smode_t lastC;                  /* a mode field kept from the previous step */

void ctrl3(const sp_t *sp, outbox_t *o)
{
  if (lastC == mVel) {                 /* depends on sp->mode.c, one step later */
    out = 10.0f;
  }
  o->m = sp->mode.b;                   /* through an output parameter */
  if (o->m == mAbs) {                  /* depends on sp->mode.b */
    out = 8.0f;
  }
  o->y = 1.0f;
  if (o->y > 0.5f) {                   /* a constant written through the output: no field */
    out = 9.0f;
  }
  lastC = sp->mode.c;
}
