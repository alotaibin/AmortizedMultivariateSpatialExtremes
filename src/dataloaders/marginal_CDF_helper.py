# -*- coding: utf-8 -*-
"""
Closed-form marginal CDF of X in the model of Gong & Huser (2022), for x < 0
(fxi_negative) and x >= 0 (fxi_positive).

The general formula is singular for some parameter values (for example
alpha * gamma * du = 1); near these values the corresponding special-case formulas
are blended in smoothly, and small denominators are kept away from zero.
Double precision (jax_enable_x64) is assumed.
"""

import jax.numpy as jnp
import jax
from jax import lax

jax.config.update("jax_enable_x64", True)

# Float64 tolerance (tighter than float32)
ISCLOSE_TOL = 1e-8


def isclose(a, b, tol=ISCLOSE_TOL):
    return jnp.abs(a - b) < tol


def soft_blend(condition_value, tolerance=ISCLOSE_TOL, blend_width=1e-6):
    """
    Convert hard boundary check to soft blend (0 to 1).
    Avoids discontinuities when jumping between formulas.
    """
    # condition_value: how close to the boundary (should be ~0 at boundary)
    distance = jnp.abs(condition_value)

    blend = jnp.where(
        distance < tolerance,
        1.0,
        jnp.where(
            distance < tolerance + blend_width,
            1.0 - (distance - tolerance) / blend_width,
            0.0
        )
    )
    return blend


def safe_denom(x, min_val=1e-12):
    """
    Prevent division by very small numbers.
    If denominator would be < min_val, clamp it to min_val.
    """
    return jnp.where(jnp.abs(x) < min_val, jnp.sign(x) * min_val, x)


# ================================================================
# NEGATIVE X CASE
# ================================================================

def fxi_negative(x, du, dl, alpha, gamma, tol=ISCLOSE_TOL):
    """Handle all negative x cases."""

    # Pre-compute parameters
    du0 = alpha * gamma * du
    dui = alpha * gamma * (1 - du)
    dl0 = alpha * (1 - gamma) * dl
    dli = alpha * (1 - gamma) * (1 - dl)

    # Smooth weights for the special cases (instead of a hard isclose() test)
    blend1 = soft_blend(alpha*(1-gamma) - 2.0, tol) * soft_blend(dl - 0.5, tol)
    blend2 = soft_blend(alpha*(1-gamma)*dl - 1.0, tol) * (1.0 - soft_blend(dl - 0.5, tol))
    blend3 = soft_blend(alpha*(1-gamma)*(1-dl) - 1.0, tol) * (1.0 - soft_blend(dl - 0.5, tol))
    blend4 = (1.0 - soft_blend(alpha*(1-gamma)*(1-dl) - 1.0, tol)) * \
             (1.0 - soft_blend(alpha*(1-gamma)*dl - 1.0, tol)) * \
             soft_blend(dl - 0.5, tol)

    # Residual
    blend_else = 1.0 - (blend1 + blend2 + blend3 + blend4)

    # Normalize
    total = blend1 + blend2 + blend3 + blend4 + blend_else
    blend1 = blend1 / total
    blend2 = blend2 / total
    blend3 = blend3 / total
    blend4 = blend4 / total
    blend_else = blend_else / total

    def case1(xn):
        return (1/8)*jnp.exp(xn)*(7 + 20*du0 + 20*dui - 6*xn - 10*xn*dui**2 +
               8*dui*du0*xn**2 + 4*dui**2*du0*xn**2 + 4*dui*du0**2*xn**2 +
               2*dui**2*du0**2*xn**2 - 24*xn*dui**2*du0 - 40*xn*dui*du0 -
               14*xn*dui**2*du0**2 - 24*xn*dui*du0**2 + 2*xn**2 - 16*xn*dui +
               17*dui**2 + 17*du0**2 + 56*dui*du0 + 44*dui**2*du0 +
               44*dui*du0**2 + 31*dui**2*du0**2 + 4*dui*xn**2 + 2*du0**2*xn**2 +
               4*du0*xn**2 + 2*dui**2*xn**2 - 16*xn*du0 - 10*xn*du0**2) \
               / (safe_denom(((dui+1)**3)*((du0+1)**3)))

    def case2(xn):
        denom1 = safe_denom(((dli-1)**2) * (dli+1) * (dli+dui) * (dli+du0))
        denom2 = safe_denom(((dui+1)**2)*((du0+1)**2)*((dli-1)**2))

        return (jnp.exp(xn/dli)*dli**5 / denom1
               + (1/4)*jnp.exp(xn)*(2*xn*dli*du0 - 7*dli*dui - 7*dli*du0 -
               9*dli*dui*du0 - 5*dli + 2*dli*dui*du0*xn + 2*xn*dli*dui +
               2*xn*dli + 3 - 2*xn - 2*xn*dui + 5*du0 + 5*dui - 2*xn*du0 -
               2*xn*dui*du0 + 7*dui*du0)
               / denom2)

    def case3(xn):
        denom1 = safe_denom(((dl0-1)**2) * (dl0+1) * (dl0+dui) * (dl0+du0))
        denom2 = safe_denom(((dui+1)**2)*((du0+1)**2)*((dl0-1)**2))

        return (jnp.exp(xn/dl0)*dl0**5 / denom1
               + (1/4)*jnp.exp(xn)*(2*xn*dl0*dui*du0 - 5*dl0 + 5*dui - 7*dl0*dui -
               7*dl0*du0 - 2*xn + 3 + 2*xn*dl0 - 2*xn*du0 - 9*dl0*dui*du0 +
               7*dui*du0 + 2*xn*dl0*du0 + 5*du0 - 2*xn*dui*du0 - 2*xn*dui)
               / denom2)

    def case4(xn):
        denom1 = safe_denom(((dl0-1)**2) * (dui+1) * (du0+1))
        denom2 = safe_denom(((dl0+1)**2)*((dl0+dui)**2)*((dl0+du0)**2)*((dl0-1)**2))

        return ((1/2)*jnp.exp(xn) / denom1
               + jnp.exp(xn/dl0)*dl0**3 *
               (-3*dl0**3 + xn*dui*du0 - xn*dl0**4 + xn*dl0*dui -
                xn*dl0**2*dui*du0 - 4*dl0**2*du0 - 4*dl0**2*dui + dl0**5 -
                xn*dl0**3*du0 + xn*dl0*du0 + 3*dl0**3*du0*dui + xn*dl0**2 +
                2*dl0**4*du0 + 2*dl0**4*dui - 5*dl0*dui*du0)
               / denom2)

    def case_else(xn):
        denom1 = safe_denom((1+dli) * (dui+dli) * (du0+dli) * (dl0-dli) * (dli-1))
        denom2 = safe_denom((dl0+1) * (dl0+dui) * (dl0+du0) * (dl0-dli) * (dl0-1))
        denom3 = safe_denom((dli-1) * (dl0-1) * (dui+1) * (du0+1))

        return (- jnp.exp(xn/dli)*dli**5 / denom1
               + jnp.exp(xn/dl0)*dl0**5 / denom2
               + (1/2)*jnp.exp(xn) / denom3)

    # Weighted combination of the cases
    c1 = case1(x)
    c2 = case2(x)
    c3 = case3(x)
    c4 = case4(x)
    c_else = case_else(x)

    result = blend1*c1 + blend2*c2 + blend3*c3 + blend4*c4 + blend_else*c_else

    return result


# ================================================================
# POSITIVE X CASE
# ================================================================

def fxi_positive(x, du, dl, alpha, gamma):
    """Handle all positive x cases."""

    # Pre-compute parameters
    du0 = alpha * gamma * du
    dui = alpha * gamma * (1 - du)
    dl0 = alpha * (1 - gamma) * dl
    dli = alpha * (1 - gamma) * (1 - dl)

    tol = ISCLOSE_TOL

    # Smooth weights for the special cases (instead of a hard isclose() test)
    blend1 = soft_blend(alpha*gamma - 2.0, tol) * soft_blend(du - 0.5, tol)
    blend2 = soft_blend(alpha*gamma*du - 1.0, tol) * (1.0 - soft_blend(du - 0.5, tol))
    blend3 = soft_blend(alpha*gamma*(1-du) - 1.0, tol) * (1.0 - soft_blend(du - 0.5, tol))
    blend4 = (1.0 - soft_blend(alpha*gamma*du - 1.0, tol)) * \
             (1.0 - soft_blend(alpha*gamma*(1-du) - 1.0, tol)) * \
             soft_blend(du - 0.5, tol)

    blend_else = 1.0 - (blend1 + blend2 + blend3 + blend4)

    # Normalize
    total = blend1 + blend2 + blend3 + blend4 + blend_else
    blend1 = blend1 / total
    blend2 = blend2 / total
    blend3 = blend3 / total
    blend4 = blend4 / total
    blend_else = blend_else / total

    def case1(xp):
        """
        The exp(-xp) and exp(xp) terms are kept separate to avoid cancellation.
        """
        denom = safe_denom(((dli+1)**3)*((1+dl0)**3))

        # Constant + polynomial terms (not multiplied by exp(xp))
        const_and_poly = (-7 - 2*dli**2*xp**2 - 4*dli*xp**2 - 10*xp*dli**2 -
                         16*xp*dli - 17*dl0**2 - 2*xp**2 - 17*dli**2 - 20*dli - 6*xp -
                         10*xp*dl0**2 - 4*xp**2*dl0 - 2*xp**2*dl0**2 - 16*xp*dl0)

        # Coefficient of exp(xp)
        exp_coeff = (8 + 24*dli**2 + 24*dli + 8*dli**3 + 24*dl0**2 + 24*dl0 +
                    8*dl0**3 + 8*dli**3*dl0**3 + 24*dli*dl0**3 + 24*dli**2*dl0**3 +
                    24*dli**3*dl0**2 + 24*dli**3*dl0 + 72*dli**2*dl0**2 +
                    72*dli*dl0 + 72*dli*dl0**2 + 72*dli**2*dl0)

        # Separate the two exponential regimes
        term1 = jnp.exp(-xp) * const_and_poly
        term2 = exp_coeff

        return (1/8) * (term1 + term2) / denom

    def case2(xp):
        denom1 = safe_denom(((dui-1)**2) * (dui+1) * (dli+dui) * (dl0+dui))
        denom2 = safe_denom(((dui-1)**2)*((dli+1)**2)*((1+dl0)**2))

        return (1 - dui**5 / (denom1 * jnp.exp(xp/dui))
               + (1/4)*(2*xp*dui*dli*dl0 + 9*dui*dli*dl0 - 2*xp*dli + 2*xp*dui - 2*xp*dl0 - 3 +
               7*dui*dli + 7*dl0*dui - 7*dli*dl0 - 5*dli + 5*dui - 5*dl0 - 2*xp +
               2*xp*dui*dli + 2*xp*dl0*dui - 2*xp*dli*dl0)
               / (denom2 * jnp.exp(xp)))

    def case3(xp):
        denom1 = safe_denom(((du0-1)**2) * (du0+1) * (dli+du0) * (dl0+du0))
        denom2 = safe_denom(((du0-1)**2)*((dli+1)**2)*((1+dl0)**2))

        return (1 + (1/4)*(-5*dli + 5*du0 - 2*xp*dli + 7*du0*dli - 2*xp*dli*dl0 - 3 +
               2*xp*du0*dli - 7*dli*dl0 + 2*xp*du0 - 5*dl0 + 9*du0*dli*dl0 - 2*xp*dl0 +
               7*du0*dl0 - 2*xp + 2*xp*dl0*du0 + 2*xp*du0*dli*dl0)
               / (denom2 * jnp.exp(xp))
               - du0**5 / (denom1 * jnp.exp(xp/du0)))

    def case4(xp):
        denom1 = safe_denom((dli+1)*(1+dl0)*((du0-1)**2))
        denom2 = safe_denom(((dli+du0)**2)*((dl0+du0)**2)*((du0-1)**2)*((du0+1)**2))

        return (1 - (1/2)*jnp.exp(-xp) / denom1
               - du0**3*(du0**5 + xp*du0**3*dli + 3*du0**3*dli*dl0 - xp*du0*dli +
               2*du0**4*dli - 4*du0**2*dl0 - 3*du0**3 - 4*du0**2*dli +
               xp*du0**4 - xp*du0**2 + 2*du0**4*dl0 + xp*dl0*du0**3 +
               xp*du0**2*dli*dl0 - xp*dli*dl0 - xp*dl0*du0 - 5*du0*dli*dl0)
               / (denom2 * jnp.exp(xp/du0)))

    def case_else(xp):
        denom1 = safe_denom((dli+du0)*(dl0+du0)*(du0-dui)*(du0-1)*(du0+1))
        denom2 = safe_denom((dli+dui)*(dl0+dui)*(du0-dui)*(dui-1)*(dui+1))
        denom3 = safe_denom((dli+1)*(dl0+1)*(dui-1)*(du0-1))

        return (1 - jnp.exp(-xp/du0)*du0**5 / denom1
               + jnp.exp(-xp/dui)*dui**5 / denom2
               - (1/2)*jnp.exp(-xp) / denom3)

    # Weighted combination of the cases
    c1 = case1(x)
    c2 = case2(x)
    c3 = case3(x)
    c4 = case4(x)
    c_else = case_else(x)

    result = blend1*c1 + blend2*c2 + blend3*c3 + blend4*c4 + blend_else*c_else

    return result


# ================================================================
# MAIN CDF FUNCTION
# ================================================================
