#include <chns_surface_tension.h>

#include "../tests.h"

using namespace dealii;
template <int dim>
void check()
{
  using namespace CHNSSurfaceTension;
  Tensor<1, dim> g, dg;
  Tensor<2, dim> H, dH;
  for (unsigned i = 0; i < dim; ++i)
  {
    g[i]  = 0.6 + 0.3 * i;
    dg[i] = 0.2 - 0.3 * i;
    for (unsigned j = 0; j < dim; ++j)
    {
      H[i][j]  = 0.2 + 0.1 * (i + j);
      dH[i][j] = 0.4 - 0.2 * (i + j);
    }
  }
  const double sigma = 0.072, h = 1e-6;
  AssertThrow((stress(g, sigma) * g).norm() < 1e-14, ExcInternalError());
  AssertThrow(stress(Tensor<1, dim>(), sigma).norm() == 0., ExcInternalError());
  AssertThrow(force(Tensor<1, dim>(), H, sigma).norm() == 0.,
              ExcInternalError());
  AssertThrow((stress_variation(g, dg, sigma) -
               (stress(g + h * dg, sigma) - stress(g - h * dg, sigma)) /
                 (2 * h))
                  .norm() < 1e-10,
              ExcInternalError());
  AssertThrow((force_variation(g, H, dg, dH, sigma) -
               (force(g + h * dg, H + h * dH, sigma) -
                force(g - h * dg, H - h * dH, sigma)) /
                 (2 * h))
                  .norm() < 1e-10,
              ExcInternalError());
  // At zero gradient the exact stress is nonsmooth. The chosen zero Clarke
  // derivative agrees with a centered difference, but NOT with a one-sided
  // derivative. Preserve this limitation explicitly: a centered check alone
  // must not be interpreted as classical differentiability at g=0.
  const Tensor<1, dim> zero;
  const auto           origin_derivative = stress_variation(zero, dg, sigma);
  AssertThrow(origin_derivative.norm() == 0., ExcInternalError());
  for (const double step : {1e-4, 1e-6, 1e-8})
  {
    const auto right = stress(step * dg, sigma) / step;
    const auto left  = -stress(-step * dg, sigma) / step;
    AssertThrow((right + left).norm() < 1e-14 && right.norm() > 1e-3 &&
                  (right - stress(dg, sigma)).norm() < 1e-14,
                ExcMessage(
                  "The one-sided cusp must not disappear with step size"));
  }
  // The strong-force derivative grows as 1/|g| when H is fixed. Check the
  // implemented derivative where it exists, using perturbations small relative
  // to |g|, without changing or regularizing the surface-tension operator.
  const auto direction = g / g.norm();
  for (const double radius : {1., 1e-2, 1e-4, 1e-6})
  {
    const auto   small_g  = radius * direction;
    const double step     = radius * 1e-4;
    const auto   analytic = force_variation(small_g, H, dg, {}, sigma);
    const auto   fd       = (force(small_g + step * dg, H, sigma) -
                     force(small_g - step * dg, H, sigma)) /
                    (2 * step);
    AssertThrow((analytic - fd).norm() < 2e-6 * std::max(1., analytic.norm()),
                ExcMessage(
                  "Incorrect force derivative at weak nonzero gradient"));
  }
  // Hessian along a planar normal must produce no capillary force.
  AssertThrow(force(g, outer_product(g, g), sigma).norm() < 1e-14,
              ExcInternalError());
  // Sphere: g=e_r, H=(I-e_r e_r)/R, so f=-sigma*(dim-1)/(2R)*e_r.
  g    = {};
  H    = {};
  g[0] = 1.;
  for (unsigned i = 1; i < dim; ++i)
    H[i][i] = 0.5;
  AssertThrow((force(g, H, sigma) + sigma * (dim - 1) / 4. * g).norm() < 1e-14,
              ExcInternalError());
  // Integral of exact linear weight across tanh is independent of width.
  for (double width : {0.5, 1., 2.})
  {
    double       integral = 0.;
    const double ds       = 40. * width / 20000.;
    for (unsigned k = 0; k < 20000; ++k)
    {
      const double s = -20. * width + (k + 0.5) * ds;
      const double c = std::cosh(s / width);
      integral += 0.5 / (width * c * c) * ds;
    }
    AssertThrow(std::abs(integral - 1.) < 1e-10, ExcInternalError());
  }
  deallog << dim << "D linear-weight stress and derivatives OK" << std::endl;
}

// Weight c = 2 f_m(phi) of the Laplace-Beltrami stress: normalization, phase
// derivative, and the weighted stress and force derivatives in (g, H, phi).
template <int dim>
void check_weight()
{
  using namespace CHNSSurfaceTension;
  Tensor<1, dim> g, dg;
  Tensor<2, dim> H, dH;
  for (unsigned i = 0; i < dim; ++i)
  {
    g[i]  = 0.6 + 0.3 * i;
    dg[i] = 0.2 - 0.3 * i;
    for (unsigned j = 0; j < dim; ++j)
    {
      H[i][j]  = 0.2 + 0.1 * (i + j);
      dH[i][j] = 0.4 - 0.2 * (i + j);
    }
  }
  const double sigma = 0.072, h = 1e-6, phi = 0.3, dphi = 0.7;
  for (unsigned int m = 0; m <= 3; ++m)
  {
    // int_{-1}^{1} f_m = 1, with f_m = c/2.
    double       integral = 0.;
    const double ds       = 2. / 20000.;
    for (unsigned k = 0; k < 20000; ++k)
      integral += 0.5 * weight(-1. + (k + 0.5) * ds, m) * ds;
    AssertThrow(std::abs(integral - 1.) < 1e-8, ExcInternalError());
    const double c  = weight(phi, m);
    const double dc = weight_derivative(phi, m) * dphi;
    AssertThrow(std::abs(
                  dc - (weight(phi + h * dphi, m) - weight(phi - h * dphi, m)) /
                         (2 * h)) < 1e-8,
                ExcInternalError());
    AssertThrow((stress_variation(g, dg, sigma, c, dc) -
                 (stress(g + h * dg, sigma, weight(phi + h * dphi, m)) -
                  stress(g - h * dg, sigma, weight(phi - h * dphi, m))) /
                   (2 * h))
                    .norm() < 1e-9,
                ExcInternalError());
    AssertThrow(
      (force_variation(g, H, dg, dH, sigma, c, dc) -
       (force(g + h * dg, H + h * dH, sigma, weight(phi + h * dphi, m)) -
        force(g - h * dg, H - h * dH, sigma, weight(phi - h * dphi, m))) /
         (2 * h))
          .norm() < 1e-9,
      ExcInternalError());
  }
  // m = 1 equals the quadratic weight (3 sqrt(2)/4) eps |grad(phi)|^2 on the
  // tanh profile phi = tanh(s / (sqrt(2) eps)).
  const double eps = 0.02;
  for (const double s : {-0.05, -0.01, 0., 0.03})
  {
    const double p    = std::tanh(s / (std::sqrt(2.) * eps));
    const double grad = (1. - p * p) / (std::sqrt(2.) * eps);
    AssertThrow(std::abs(0.5 * weight(p, 1) * grad -
                         0.75 * std::sqrt(2.) * eps * grad * grad) <
                  1e-12 * grad,
                ExcInternalError());
  }
  deallog << dim << "D weighted stress and derivatives OK" << std::endl;
}
int main()
{
  initlog();
  check<2>();
  check<3>();
  check_weight<2>();
  check_weight<3>();
}
