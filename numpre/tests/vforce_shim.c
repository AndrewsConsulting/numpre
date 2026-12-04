/* Test stand-in for Apple vForce (same signatures), used only with the
   `vforce-shim` feature on non-Apple systems to exercise numpre's Accelerate
   code path. On macOS the real Accelerate framework is linked instead. */
#include <math.h>
#define SHIM(name, T, fn) void name(T *y, const T *x, const int *n) { for (int i = 0; i < *n; i++) y[i] = fn(x[i]); }
SHIM(vvexpf, float, expf)
SHIM(vvexp, double, exp)
SHIM(vvlogf, float, logf)
SHIM(vvlog, double, log)
SHIM(vvsqrtf, float, sqrtf)
SHIM(vvsqrt, double, sqrt)
SHIM(vvtanhf, float, tanhf)
SHIM(vvtanh, double, tanh)
