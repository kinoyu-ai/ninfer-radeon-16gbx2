#pragma once

#include <cmath>
#include <limits>

#ifndef CUDART_INF_F
#define CUDART_INF_F (__builtin_huge_valf())
#endif
#ifndef CUDART_INF
#define CUDART_INF (__builtin_huge_val())
#endif
#ifndef CUDART_NAN_F
#define CUDART_NAN_F (__builtin_nanf(""))
#endif
#ifndef CUDART_NAN
#define CUDART_NAN (__builtin_nan(""))
#endif
#ifndef CUDART_PI_F
#define CUDART_PI_F 3.141592654f
#endif
#ifndef CUDART_PI
#define CUDART_PI 3.14159265358979323846
#endif
#ifndef CUDART_SQRT_HALF_F
#define CUDART_SQRT_HALF_F 0.707106781f
#endif
#ifndef CUDART_SQRT_HALF
#define CUDART_SQRT_HALF 0.70710678118654752440
#endif
#ifndef CUDART_SQRT_TWO_F
#define CUDART_SQRT_TWO_F 1.414213562f
#endif
#ifndef CUDART_NORM_HUGE_F
#define CUDART_NORM_HUGE_F 3.402823466e+38f
#endif
