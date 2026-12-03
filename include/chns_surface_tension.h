#ifndef CHNS_SURFACE_TENSION_H
#define CHNS_SURFACE_TENSION_H

#include <deal.II/base/tensor.h>

#include <algorithm>
#include <cmath>

/** Diffuse surface stress T = sigma f(phi) |grad(phi)| (I - n n), with the
 * weight f_m(phi) = (1 - phi^2)^m / I_m, I_m = int_{-1}^{1} (1 - phi^2)^m.
 * int f_m(phi) |grad(phi)| ds = 1 across any monotone profile: m = 0 is the
 * linear weight |grad(phi)|/2, m = 1 equals the quadratic weight
 * (3 sqrt(2)/4) epsilon |grad(phi)|^2 on the tanh profile. Since
 * (I - n n) grad(phi) = 0, div(T) = 2 f_m(phi) times the m = 0 force.
 * The functions below take c = 2 f_m(phi) and dc = c'(phi) dphi.
 * No floor is added to |grad(phi)|.
 * At zero gradient the stress is zero; Newton uses the zero generalized
 * derivative. The elementwise divergence is for residual stabilization only:
 * visualization must retain interelement stress jumps through weak recovery.
 */
namespace CHNSSurfaceTension
{
  using namespace dealii;

  // c = 2 f_m(phi), with 1 - phi^2 clamped at 0 outside [-1, 1].
  inline double weight(const double phi, const unsigned int m)
  {
    if (m == 0)
      return 1.;
    double integral = 2.; // I_m = I_{m-1} 2m / (2m + 1)
    for (unsigned int k = 1; k <= m; ++k)
      integral *= 2. * k / (2. * k + 1.);
    return 2. * std::pow(std::max(1. - phi * phi, 0.), m) / integral;
  }

  inline double weight_derivative(const double phi, const unsigned int m)
  {
    if (m == 0 || std::abs(phi) >= 1.)
      return 0.;
    return -2. * m * phi / (1. - phi * phi) * weight(phi, m);
  }

  template <int dim>
  Tensor<2, dim>
  stress(const Tensor<1, dim> &g, const double sigma, const double c = 1.)
  {
    Tensor<2, dim> T;
    const double   r = g.norm();
    if (r == 0.)
      return T;
    const auto n = g / r;
    T            = -outer_product(n, n);
    for (unsigned int d = 0; d < dim; ++d)
      T[d][d] += 1.;
    return (0.5 * c * sigma * r) * T;
  }

  template <int dim>
  Tensor<2, dim> stress_variation(const Tensor<1, dim> &g,
                                  const Tensor<1, dim> &dg,
                                  const double          sigma,
                                  const double          c  = 1.,
                                  const double          dc = 0.)
  {
    Tensor<2, dim> dT;
    const double   r = g.norm();
    if (r == 0.)
      return dT;
    const auto   n  = g / r;
    const double dr = n * dg;
    dT = dr * outer_product(n, n) - outer_product(dg, n) - outer_product(n, dg);
    for (unsigned int d = 0; d < dim; ++d)
      dT[d][d] += dr;
    return (0.5 * c * sigma) * dT + dc * stress(g, sigma);
  }

  // div(T) = -sigma/2 n (trace(H) - n.H.n), for smooth phi.
  template <int dim>
  Tensor<1, dim> force(const Tensor<1, dim> &g,
                       const Tensor<2, dim> &H,
                       const double          sigma,
                       const double          c = 1.)
  {
    const double r = g.norm();
    if (r == 0.)
      return {};
    const auto n = g / r;
    return (-0.5 * c * sigma * (trace(H) - n * (H * n))) * n;
  }

  template <int dim>
  Tensor<1, dim> force_variation(const Tensor<1, dim> &g,
                                 const Tensor<2, dim> &H,
                                 const Tensor<1, dim> &dg,
                                 const Tensor<2, dim> &dH,
                                 const double          sigma,
                                 const double          c  = 1.,
                                 const double          dc = 0.)
  {
    const double r = g.norm();
    if (r == 0.)
      return {};
    const auto n  = g / r;
    const auto dn = (dg - (n * dg) * n) / r;
    return -0.5 * c * sigma *
             ((trace(H) - n * (H * n)) * dn +
              (trace(dH) - dn * (H * n) - n * (H * dn) - n * (dH * n)) * n) +
           dc * force(g, H, sigma);
  }
} // namespace CHNSSurfaceTension
#endif
