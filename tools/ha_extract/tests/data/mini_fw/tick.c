/* Minimal fitness case for the CORA target (tests/test_cora_tick.py): one rate block in which
 * block 1 writes a value and block 2 branches on that value in the same tick. Between ticks the
 * memory is held; at each tick exactly one update is applied. */
#define RATE_MAIN_LOOP 1000
#define TICK_RATE 500
#define RATE_DO_EXECUTE(RATE_HZ, TICK) ((TICK) % (RATE_MAIN_LOOP / (RATE_HZ)) == 0)

typedef struct { float a; } in_t;
typedef struct { float y; } out_t;

static float acc;                       /* memory: held between ticks */
static float v;

void tickCtrl(const in_t *in, out_t *out, unsigned int step)
{
  if (RATE_DO_EXECUTE(TICK_RATE, step)) {
    v = in->a - 2.0f * acc;             /* block 1: write */
    if (v > 1.0f) {                     /* block 2: branch on the value just written */
      acc = 0.0f;
    } else {
      acc = acc + 0.5f * v;
    }
  }
  out->y = acc;
}
