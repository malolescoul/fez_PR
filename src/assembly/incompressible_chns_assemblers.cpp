
#include <assembly/incompressible_chns_assemblers.h>
#include <chns_energy.h>
#include <components_ordering.h>
#include <copy_data.h>
#include <parameter_reader.h>
#include <scratch_data.h>

namespace Assembly
{
  namespace IncompressibleCHNS
  {
    namespace
    {
      /**
       * Scratch data for VolumeAssembler::assemble_matrix(). Each thread keeps
       * one instance across calls, so that these vectors are only reallocated
       * when the number of dofs per cell grows.
       *
       * Entries are not reset between calls: every entry read by the
       * assembler is first written on the same quadrature point.
       */
      template <int dim>
      struct MatrixWorkspace
      {
        void reinit(const unsigned int n)
        {
          to_mult_by_phi_u_i_momentum.resize(n);
          to_mult_by_phi_u_i_potential.resize(n);
          phi_u_j_x_grad_phi.resize(n);
          to_mult_by_phi_phi_i.resize(n);
          strong_residual_momentum_variation.resize(n);
          pspg_residual_variation.resize(n);
          strong_residual_tracer_variation.resize(n);

          supg_velocity_variation.resize(n);
          mobility_variation.resize(n);
          additional_momentum_variation.resize(n);
          correction_flux_variation.resize(n);

          strong_residual_momentum_x_variation.resize(n);
          momentum_supg_velocity_x_variation.resize(n);
          strong_residual_tracer_x_variation.resize(n);
          trace_grad_phi_x_moving.resize(n);
          supg_velocity_x_variation.resize(n);
          grad_phi_x_moving_times_residual.resize(n);
          to_mult_by_phi_u_i_moving_mesh.resize(n);
          to_mult_by_grad_phi_u_i_moving_mesh.resize(n);
          p_x_tr_G_j.resize(n);
          to_mult_by_phi_p_i_moving_mesh.resize(n);
          to_mult_by_phi_phi_i_moving_mesh.resize(n);
          to_mult_by_grad_phi_phi_i_moving_mesh.resize(n);
          to_mult_by_phi_mu_i_moving_mesh.resize(n);
          to_mult_by_grad_phi_mu_i_moving_mesh.resize(n);
        }

        std::vector<Tensor<1, dim>> to_mult_by_phi_u_i_momentum;
        std::vector<Tensor<1, dim>> to_mult_by_phi_u_i_potential;
        std::vector<double>         phi_u_j_x_grad_phi;
        std::vector<double>         to_mult_by_phi_phi_i;
        std::vector<Tensor<1, dim>> strong_residual_momentum_variation;
        std::vector<Tensor<1, dim>> pspg_residual_variation;
        std::vector<double>         strong_residual_tracer_variation;

        std::vector<Tensor<1, dim>> supg_velocity_variation;
        std::vector<double>         mobility_variation;
        std::vector<Tensor<1, dim>> additional_momentum_variation;
        std::vector<Tensor<1, dim>> correction_flux_variation;

        // Moving mesh
        std::vector<Tensor<1, dim>> strong_residual_momentum_x_variation;
        std::vector<double>         strong_residual_tracer_x_variation;
        std::vector<double>         trace_grad_phi_x_moving;
        std::vector<Tensor<1, dim>> supg_velocity_x_variation;
        std::vector<Tensor<1, dim>> momentum_supg_velocity_x_variation;
        std::vector<Tensor<1, dim>> grad_phi_x_moving_times_residual;
        std::vector<Tensor<1, dim>> to_mult_by_phi_u_i_moving_mesh;
        std::vector<Tensor<2, dim>> to_mult_by_grad_phi_u_i_moving_mesh;
        std::vector<double>         p_x_tr_G_j;
        std::vector<double>         to_mult_by_phi_p_i_moving_mesh;
        std::vector<double>         to_mult_by_phi_phi_i_moving_mesh;
        std::vector<Tensor<1, dim>> to_mult_by_grad_phi_phi_i_moving_mesh;
        std::vector<double>         to_mult_by_phi_mu_i_moving_mesh;
        std::vector<Tensor<1, dim>> to_mult_by_grad_phi_mu_i_moving_mesh;
      };
    } // namespace


    template <int dim,
              typename ScratchData,
              typename CopyData,
              unsigned int assembly_flags>
    void
    VolumeAssembler<dim, ScratchData, CopyData, assembly_flags>::assemble_rhs(
      const ScratchData &scratch_data,
      CopyData          &copy_data) const
    {
      auto &sd = scratch_data;

      if constexpr (BaseType::with_stabilization)
        Assert(
          sd.enable_stabilization,
          ExcMessage(
            "The assemblers for the incompressible Cahn-Hilliard Navier-Stokes "
            "equations are "
            "set to assemble SUPG-PSPG stabilization terms, but computation of "
            "the required data was not enabled in the provided ScratchData."));
      if constexpr (BaseType::with_tracer_stabilization)
        Assert(
          sd.enable_tracer_stabilization,
          ExcMessage(
            "The assemblers for the incompressible Cahn-Hilliard Navier-Stokes "
            "equations are "
            "set to assemble SUPG stabilization term for the tracer equation, "
            "but computation of "
            "the required data was not enabled in the provided ScratchData."));

      // Grad-div stabilization: the Jacobian has no mesh position variation.
      const double gamma_grad_div = sd.grad_div_coefficient;
      if constexpr (BaseType::with_moving_mesh)
        AssertThrow(gamma_grad_div == 0. && !sd.conservative_tracer_transport,
                    ExcMessage("Grad-div stabilization and conservative "
                               "tracer transport are not implemented for "
                               "moving meshes."));
      // Conservative tracer transport adds phi div(u) to u . grad(phi)
      const double conservative = sd.conservative_tracer_transport ? 1. : 0.;

      auto &local_rhs = copy_data.local_rhs(sd.active_fe_index);

      const double k                     = sd.laplace_beltrami ? 0. : 1.;
      const double sigma_tilde_over_eps  = sd.sigma_tilde / sd.epsilon;
      const double sigma_tilde_times_eps = sd.sigma_tilde * sd.epsilon;

      Tensor<1, dim> strong_residual_momentum;
      double         strong_residual_tracer;
      double         tau, tau_tracer;

      for (unsigned int q = 0; q < sd.n_q_points; ++q)
      {
        const double JxW_moving = sd.JxW_moving[q];
        const double rho        = sd.density[q];
        const double eta        = sd.dynamic_viscosity[q];
        const auto  &body_force = sd.body_forces[q];

        const auto  &dudt       = sd.present_velocity_time_derivatives[q];
        const auto  &u          = sd.present_velocity_values[q];
        const auto  &grad_u     = sd.present_velocity_gradients[q];
        const auto  &sym_grad_u = sd.present_velocity_sym_gradients[q];
        const double div_u      = sd.present_velocity_divergence[q];
        const auto  &source_u   = sd.source_term_velocity[q];

        auto u_conv = u;
        if constexpr (BaseType::with_moving_mesh)
        {
          // ALE contribution
          const auto &dxdt = sd.present_mesh_velocity_values[q];
          u_conv -= dxdt;
        }

        const auto &p        = sd.present_pressure_values[q];
        const auto &source_p = sd.source_term_pressure[q];

        const auto  phase_flux     = sd.get_phase_flux(q);
        const auto &diffusive_flux = sd.diffusive_flux[q];
        const auto &dphidt         = sd.tracer_time_derivatives[q];
        const auto &phi            = sd.tracer_values[q];
        const auto &grad_phi       = sd.tracer_gradients[q];
        const auto &mu             = sd.potential_values[q];
        const auto &grad_mu        = sd.potential_gradients[q];
        const auto &source_phi     = sd.source_term_tracer[q];
        const auto &source_mu      = sd.source_term_potential[q];

        auto supg_velocity = u_conv;
        if constexpr (BaseType::with_stabilization)
          supg_velocity += (sd.diffusive_flux_factor / rho) * phase_flux;

        const auto to_mult_by_phi_u_i =
          rho * (dudt + grad_u * u_conv - body_force) + diffusive_flux +
          k * phi * grad_mu + source_u;
        const auto to_mult_by_phi_phi_i =
          dphidt + u_conv * grad_phi + conservative * phi * div_u + source_phi;
        const auto to_mult_by_phi_mu_i =
          mu - sigma_tilde_over_eps * phi * (phi * phi - 1.) + source_mu;

        const auto &phi_u          = sd.phi_u[q];
        const auto &grad_phi_u     = sd.grad_phi_u[q];
        const auto &sym_grad_phi_u = sd.sym_grad_phi_u[q];
        const auto &div_phi_u      = sd.div_phi_u[q];
        const auto &phi_p          = sd.phi_p[q];
        const auto &grad_phi_p     = sd.grad_phi_p[q];
        const auto &phi_phi        = sd.shape_phi[q];
        const auto &grad_phi_phi   = sd.grad_shape_phi[q];
        const auto &phi_mu         = sd.shape_mu[q];
        const auto &grad_phi_mu    = sd.grad_shape_mu[q];

        double inv_rho = 0.;
        if constexpr (BaseType::with_stabilization)
        {
          tau     = sd.tau_supg_velocity[q];
          inv_rho = 1. / rho;

          // Compute strong residual of the momentum equation, in force units
          // (i.e. multiplied by the density). The SUPG and PSPG test operators
          // are ((u_conv + J/rho) . grad(v)) and grad(q) / rho.
          // Tau keeps its existing definition based on u_conv.
          strong_residual_momentum = CHNSEnergy::momentum_residual<dim>(sd, q);
        }

        if constexpr (BaseType::with_tracer_stabilization)
        {
          tau_tracer = sd.tau_supg_tracer[q];

          // Compute strong residual of the tracer equation
          strong_residual_tracer = CHNSEnergy::phase_residual<dim>(sd, q);
        }

        for (unsigned int i = 0; i < sd.dofs_per_cell; ++i)
        {
          const unsigned int comp_i   = sd.components[i];
          const bool         i_is_u   = this->ordering.is_velocity(comp_i);
          const bool         i_is_p   = this->ordering.is_pressure(comp_i);
          const bool         i_is_phi = this->ordering.is_tracer(comp_i);
          const bool         i_is_mu  = this->ordering.is_potential(comp_i);

          double local_rhs_i = i_is_p ? -phi_p[i] * (-div_u + source_p) : 0.;

          // Momentum equation
          if (i_is_u)
          {
            local_rhs_i -=
              phi_u[i] * to_mult_by_phi_u_i - div_phi_u[i] * p +
              2. * eta * scalar_product(sym_grad_phi_u[i], sym_grad_u);
            // Grad-div stabilization, consistent with div(u) = source_p
            local_rhs_i -= gamma_grad_div * (div_u - source_p) * div_phi_u[i];
            if (sd.laplace_beltrami)
              local_rhs_i -=
                scalar_product(CHNSSurfaceTension::stress(
                                 grad_phi,
                                 sd.surface_tension,
                                 CHNSSurfaceTension::weight(
                                   phi, sd.laplace_beltrami_weight_exponent)),
                               grad_phi_u[i]);

            if constexpr (BaseType::with_stabilization)
              // SUPG stabilization
              local_rhs_i -= tau * (strong_residual_momentum *
                                    (grad_phi_u[i] * supg_velocity));
          }

          // Continuity equation
          else if (i_is_p)
          {
            if constexpr (BaseType::with_stabilization)
              // PSPG stabilization
              local_rhs_i +=
                tau * inv_rho * (strong_residual_momentum * grad_phi_p[i]);
          }

          // Tracer equation
          else if (i_is_phi)
          {
            local_rhs_i -=
              phi_phi[i] * to_mult_by_phi_phi_i + grad_phi_phi[i] * phase_flux;

            if constexpr (BaseType::with_tracer_stabilization)
              // Tracer SUPG stabilization
              local_rhs_i -= tau_tracer * (u_conv * grad_phi_phi[i]) *
                             strong_residual_tracer;
          }

          // Potential equation
          else if (i_is_mu)
          {
            local_rhs_i -= phi_mu[i] * to_mult_by_phi_mu_i -
                           sigma_tilde_times_eps * (grad_phi_mu[i] * grad_phi);
          }

          local_rhs(i) += local_rhs_i * JxW_moving;
        }
      }

      if constexpr (BaseType::with_enlarged)
        assemble_psi_equation_rhs<dim>(this->ordering, sd, local_rhs);
    }


    template <int dim,
              typename ScratchData,
              typename CopyData,
              unsigned int assembly_flags>
    void VolumeAssembler<dim, ScratchData, CopyData, assembly_flags>::
      assemble_matrix(const ScratchData &scratch_data,
                      CopyData          &copy_data) const
    {
      auto &sd           = scratch_data;
      auto &local_matrix = copy_data.local_matrix(sd.active_fe_index);

      const double bdf_c0         = sd.bdf_c0;
      const double gamma_grad_div = sd.grad_div_coefficient;
      const double conservative   = sd.conservative_tracer_transport ? 1. : 0.;
      const double k              = sd.laplace_beltrami ? 0. : 1.;
      const double sigma_tilde_over_eps  = sd.sigma_tilde / sd.epsilon;
      const double sigma_tilde_times_eps = sd.sigma_tilde * sd.epsilon;

      thread_local MatrixWorkspace<dim> ws;
      ws.reinit(sd.dofs_per_cell);

      auto &to_mult_by_phi_u_i_momentum  = ws.to_mult_by_phi_u_i_momentum;
      auto &to_mult_by_phi_u_i_potential = ws.to_mult_by_phi_u_i_potential;
      auto &phi_u_j_x_grad_phi           = ws.phi_u_j_x_grad_phi;
      auto &to_mult_by_phi_phi_i         = ws.to_mult_by_phi_phi_i;
      auto &strong_residual_momentum_variation =
        ws.strong_residual_momentum_variation;

      // Variation of strong_residual_momentum / rho, tested by PSPG
      auto &pspg_residual_variation = ws.pspg_residual_variation;
      auto &strong_residual_tracer_variation =
        ws.strong_residual_tracer_variation;

      // Variations of the SUPG velocity of the momentum equation, which
      // depends on u, phi and mu through the phase flux, and of the variable
      // mobility and profile correction flux
      auto &supg_velocity_variation       = ws.supg_velocity_variation;
      auto &mobility_variation            = ws.mobility_variation;
      auto &additional_momentum_variation = ws.additional_momentum_variation;
      auto &correction_flux_variation     = ws.correction_flux_variation;
      const bool additional_flux =
        sd.variable_mobility || !sd.profile_correction_flux.empty();

      Tensor<1, dim> strong_residual_momentum;
      Tensor<1, dim> strong_residual_momentum_variation_phi_phi;
      double         strong_residual_tracer;
      Tensor<1, dim> supg_velocity_dot_grad_phi_u_i, residual_dot_grad_phi_u_i;
      double         tracer_variation_momentum_i;
      double         residual_dot_supg_velocity_dot_grad_phi_u_i;
      double         residual_dot_grad_phi_p_i;
      double         u_conv_dot_grad_phi_phi_i;
      Tensor<1, dim> residual_tracer_dot_grad_phi_phi_i;
      double         tau, tau_tracer;

      const auto u_lower = this->ordering.u_lower;

      const SymmetricTensor<2, dim> identity_tensor =
        unit_symmetric_tensor<dim>();

      //
      // Moving mesh related data
      //
      const std::vector<Tensor<1, dim>> *phi_x;
      const std::vector<Tensor<2, dim>> *grad_phi_x_moving;
      const std::vector<Tensor<3, dim>> *hessian_phi_x_moving;

      // x-variation of the SUPG/PSPG strong residuals (at constant tau), used
      // by the momentum, continuity and tracer rows.
      auto &strong_residual_momentum_x_variation =
        ws.strong_residual_momentum_x_variation;
      auto &strong_residual_tracer_x_variation =
        ws.strong_residual_tracer_x_variation;

      // x-variation of the SUPG/PSPG test operators, written so that the
      // position columns only need dot products with per-row quantities:
      // trace(G_j), the velocities w_j such that (v_supg . grad) v varies as
      // grad(v) w_j (for the ALE convective velocity of the tracer equation,
      // and for the SUPG velocity of the momentum equation), and G_j times the
      // strong momentum residual.
      auto &trace_grad_phi_x_moving   = ws.trace_grad_phi_x_moving;
      auto &supg_velocity_x_variation = ws.supg_velocity_x_variation;
      auto &momentum_supg_velocity_x_variation =
        ws.momentum_supg_velocity_x_variation;
      auto &grad_phi_x_moving_times_residual =
        ws.grad_phi_x_moving_times_residual;
      auto &to_mult_by_phi_u_i_moving_mesh = ws.to_mult_by_phi_u_i_moving_mesh;
      auto &to_mult_by_grad_phi_u_i_moving_mesh =
        ws.to_mult_by_grad_phi_u_i_moving_mesh;
      auto &p_x_tr_G_j                     = ws.p_x_tr_G_j;
      auto &to_mult_by_phi_p_i_moving_mesh = ws.to_mult_by_phi_p_i_moving_mesh;
      auto &to_mult_by_phi_phi_i_moving_mesh =
        ws.to_mult_by_phi_phi_i_moving_mesh;
      auto &to_mult_by_grad_phi_phi_i_moving_mesh =
        ws.to_mult_by_grad_phi_phi_i_moving_mesh;
      auto &to_mult_by_phi_mu_i_moving_mesh =
        ws.to_mult_by_phi_mu_i_moving_mesh;
      auto &to_mult_by_grad_phi_mu_i_moving_mesh =
        ws.to_mult_by_grad_phi_mu_i_moving_mesh;

#if defined(WITH_GRADIENT_OF_SOURCE_TERMS)
      const Tensor<2, dim> *grad_source_term_velocity;
      const Tensor<1, dim> *grad_source_pressure;
      const Tensor<1, dim> *grad_source_tracer;
      const Tensor<1, dim> *grad_source_potential;
#endif

      for (unsigned int q = 0; q < sd.n_q_points; ++q)
      {
        const double mobility = sd.get_mobility(q);
        const double diffusive_flux_factor =
          sd.diffusive_flux_factor * mobility;
        const double JxW_moving = sd.JxW_moving[q];
        const double rho        = sd.density[q];
        const double eta        = sd.dynamic_viscosity[q];
        const double drhodphi   = sd.derivative_density_wrt_tracer[q];
        const auto   body_force = sd.body_forces[q];
        const double detadphi   = sd.derivative_dynamic_viscosity_wrt_tracer[q];

        // Quadrature point data is copied rather than referenced: stores to
        // the local matrix and to the per-j vectors below could otherwise
        // alias it, forcing reloads in the j loops.
        const auto   dudt       = sd.present_velocity_time_derivatives[q];
        const auto   u          = sd.present_velocity_values[q];
        const auto   grad_u     = sd.present_velocity_gradients[q];
        const auto   sym_grad_u = sd.present_velocity_sym_gradients[q];
        const double div_u      = sd.present_velocity_divergence[q];
        const auto   lap_u      = sd.present_velocity_laplacians[q];
        const auto   grad_div_u = sd.present_velocity_grad_div[q];
        const auto   source_u   = sd.source_term_velocity[q];

        auto u_conv = u;
        if constexpr (BaseType::with_moving_mesh)
        {
          const auto &dxdt = sd.present_mesh_velocity_values[q];
          u_conv -= dxdt;
        }
        const auto u_dot_grad_u_ale = grad_u * u_conv;

        const double                p        = sd.present_pressure_values[q];
        [[maybe_unused]] const auto grad_p   = sd.present_pressure_gradients[q];
        const double                source_p = sd.source_term_pressure[q];

        const auto   phase_flux = sd.get_phase_flux(q);
        const double dphidt     = sd.tracer_time_derivatives[q];
        const double phi        = sd.tracer_values[q];
        const auto   grad_phi   = sd.tracer_gradients[q];
        const double mu         = sd.potential_values[q];
        const auto   grad_mu    = sd.potential_gradients[q];
        const double source_phi = sd.source_term_tracer[q];
        const double source_mu  = sd.source_term_potential[q];

        auto supg_velocity = u_conv;
        if constexpr (BaseType::with_stabilization)
          supg_velocity += (sd.diffusive_flux_factor / rho) * phase_flux;

        const auto &phi_u            = sd.phi_u[q];
        const auto &grad_phi_u       = sd.grad_phi_u[q];
        const auto &sym_grad_phi_u   = sd.sym_grad_phi_u[q];
        const auto &div_phi_u        = sd.div_phi_u[q];
        const auto &laplacian_phi_u  = sd.laplacian_phi_u[q];
        const auto &grad_div_phi_u   = sd.grad_div_phi_u[q];
        const auto &phi_p            = sd.phi_p[q];
        const auto &grad_phi_p       = sd.grad_phi_p[q];
        const auto &phi_phi          = sd.shape_phi[q];
        const auto &grad_phi_phi     = sd.grad_shape_phi[q];
        const auto &phi_mu           = sd.shape_mu[q];
        const auto &grad_phi_mu      = sd.grad_shape_mu[q];
        const auto &laplacian_phi_mu = sd.laplacian_shape_mu[q];

        //
        // Moving mesh related data
        //
        if constexpr (BaseType::with_moving_mesh)
        {
          phi_x             = &sd.phi_x[q];
          grad_phi_x_moving = &sd.grad_phi_x_moving[q];
          if constexpr (BaseType::with_ale_stabilization)
            hessian_phi_x_moving = &sd.hessian_phi_x_moving[q];

#if defined(WITH_GRADIENT_OF_SOURCE_TERMS)
          grad_source_term_velocity = &sd.grad_source_velocity[q];
          grad_source_pressure      = &sd.grad_source_pressure[q];
          grad_source_tracer        = &sd.grad_source_tracer[q];
          grad_source_potential     = &sd.grad_source_potential[q];
#endif
        }

        // Precompute shape functions-independent terms
        const auto to_mult_by_phi_u_i_phi_phi_j =
          (drhodphi * (dudt + u_dot_grad_u_ale - body_force) + k * grad_mu);

        const auto momentum_partial_residual =
          rho * (dudt - body_force + u_dot_grad_u_ale) + k * phi * grad_mu +
          source_u;
        const auto phi_partial_residual =
          dphidt + u_conv * grad_phi + source_phi;
        const auto mu_partial_residual =
          mu - sigma_tilde_over_eps * phi * (phi * phi - 1.) + source_mu;

        // Derivative w.r.t. phi of sigma_tilde_over_eps * phi * (phi^2 - 1)
        const double double_well_derivative =
          sigma_tilde_over_eps * (3. * phi * phi - 1.);

        double inv_rho      = 0.;
        double dinvrho_dphi = 0.;

        if constexpr (BaseType::with_stabilization)
        {
          tau          = sd.tau_supg_velocity[q];
          inv_rho      = 1. / rho;
          dinvrho_dphi = -drhodphi * inv_rho * inv_rho;

          // Compute strong residual of the momentum equation, in force units
          // (i.e. multiplied by the density); see the rhs assembler for the
          // corresponding test operators.
          strong_residual_momentum = CHNSEnergy::momentum_residual<dim>(sd, q);

          strong_residual_momentum_variation_phi_phi =
            to_mult_by_phi_u_i_phi_phi_j - detadphi * (lap_u + grad_div_u);
        }

        if constexpr (BaseType::with_tracer_stabilization)
        {
          tau_tracer = sd.tau_supg_tracer[q];

          // Compute strong residual of the tracer equation
          strong_residual_tracer = CHNSEnergy::phase_residual<dim>(sd, q);
        }

        // Clipping phi makes the density constant outside [-1, 1].
        const double supg_dinvrho_dphi =
          sd.tracer_limiter(phi) != phi ? 0. : dinvrho_dphi;

        // Weight of the Laplace-Beltrami capillary stress and its derivative
        // w.r.t. phi
        double lb_weight = 0., lb_weight_derivative = 0.;
        if (sd.laplace_beltrami)
        {
          lb_weight =
            CHNSSurfaceTension::weight(phi,
                                       sd.laplace_beltrami_weight_exponent);
          lb_weight_derivative = CHNSSurfaceTension::weight_derivative(
            phi, sd.laplace_beltrami_weight_exponent);
        }

        CahnHilliard::ProfileCorrectionLinearization<dim> correction;
        if (!sd.profile_correction_flux.empty())
        {
          const Tensor<2, dim> hessian = BaseType::with_tracer_stabilization ?
                                           sd.tracer_hessians[q] :
                                           Tensor<2, dim>();
          if (sd.profile_correction_normal.empty())
            CahnHilliard::evaluate_profile_correction(
              phi,
              grad_phi,
              hessian,
              sd.epsilon,
              BaseType::with_tracer_stabilization,
              &correction);
          else
            // The normal is frozen: only phi and its derivatives vary.
            CahnHilliard::evaluate_frozen_normal_correction(
              phi,
              grad_phi,
              hessian,
              sd.epsilon,
              sd.profile_correction_normal[q],
              BaseType::with_tracer_stabilization,
              &correction);
        }

        // Variation of the mobility w.r.t. the j-th dof, through phi, u and
        // grad(phi)
        const auto mobility_variation_j = [&](const unsigned int j) {
          const auto &evaluation = sd.mobility_evaluation[q];
          return evaluation.derivative_wrt_tracer * phi_phi[j] +
                 evaluation.derivative_wrt_velocity * phi_u[j] +
                 evaluation.derivative_wrt_tracer_gradient * grad_phi_phi[j];
        };

        // Variation of the gradient of the mobility w.r.t. the j-th dof
        const auto mobility_gradient_variation_j = [&](const unsigned int j) {
          return sd.mobility_gradient_variation(q,
                                                phi_phi[j],
                                                phi_u[j],
                                                grad_phi_u[j],
                                                grad_phi_phi[j],
                                                sd.gradient_dependent_mobility ?
                                                  sd.hessian_shape_phi[q][j] :
                                                  Tensor<2, dim>());
        };

        /**
         * Precompute the quantities depending only on j. Each one is the
         * variation w.r.t. one variable, and is only computed (and read) for
         * the dofs of that variable, since it vanishes for the other dofs.
         * As in the stabilized NS assembler, tau is kept constant in the
         * Newton Jacobian; only the residual and test operator are
         * linearized. The variation of strong_residual_momentum / rho, tested
         * by PSPG, also accounts for the variation of the density with the
         * tracer. The variations w.r.t. position are computed separately
         * below.
         */

        // Variations w.r.t. velocity
        for (const unsigned int j : sd.velocity_dofs)
        {
          const auto &phi_u_j      = phi_u[j];
          const auto &grad_phi_u_j = grad_phi_u[j];

          // The mobility may depend on the velocity
          double dM = 0.;
          if (sd.variable_mobility)
          {
            dM                    = mobility_variation_j(j);
            mobility_variation[j] = dM;
          }
          if (additional_flux)
            additional_momentum_variation[j] =
              sd.diffusive_flux_factor * (grad_u * (dM * grad_mu));

          // Read by the velocity columns of the momentum equation in the
          // generic variant, and by the SUPG strong residual
          if constexpr (!BaseType::with_lagrange ||
                        BaseType::with_stabilization)
            to_mult_by_phi_u_i_momentum[j] =
              rho *
                (bdf_c0 * phi_u_j + grad_phi_u_j * u_conv + grad_u * phi_u_j) +
              sd.diffusive_flux_factor * grad_phi_u_j * phase_flux;

          phi_u_j_x_grad_phi[j] =
            phi_u_j * grad_phi + conservative * phi * div_phi_u[j];

          if constexpr (BaseType::with_stabilization)
          {
            // Tau stays frozen, but the direction depends on u, phi and mu.
            supg_velocity_variation[j] =
              phi_u_j + sd.diffusive_flux_factor * inv_rho * dM * grad_mu;

            strong_residual_momentum_variation[j] =
              to_mult_by_phi_u_i_momentum[j] -
              eta * (laplacian_phi_u[j] + grad_div_phi_u[j]) -
              2. * detadphi * (sym_grad_phi_u[j] * grad_phi);
            if (additional_flux)
              strong_residual_momentum_variation[j] +=
                additional_momentum_variation[j];
            pspg_residual_variation[j] =
              inv_rho * strong_residual_momentum_variation[j];
          }

          if constexpr (BaseType::with_tracer_stabilization)
          {
            strong_residual_tracer_variation[j] = phi_u_j_x_grad_phi[j];
            if (sd.variable_mobility)
              strong_residual_tracer_variation[j] -=
                dM * sd.potential_laplacians[q] +
                mobility_gradient_variation_j(j) * grad_mu;
          }
        }

        // Variations w.r.t. pressure
        if constexpr (BaseType::with_stabilization)
          for (const unsigned int j : sd.pressure_dofs)
          {
            strong_residual_momentum_variation[j] = grad_phi_p[j];
            pspg_residual_variation[j] =
              inv_rho * strong_residual_momentum_variation[j];
          }

        // Variations w.r.t. tracer
        for (const unsigned int j : sd.tracer_dofs)
        {
          double dM = 0.;
          if (sd.variable_mobility)
          {
            dM                    = mobility_variation_j(j);
            mobility_variation[j] = dM;
          }
          CahnHilliard::ProfileCorrection<dim> dcorrection;
          if (!sd.profile_correction_flux.empty())
          {
            dcorrection =
              correction.variation(phi_phi[j],
                                   grad_phi_phi[j],
                                   BaseType::with_tracer_stabilization ?
                                     sd.hessian_shape_phi[q][j] :
                                     Tensor<2, dim>());
            // The strain ratio is frozen: it scales the flux variation, and
            // its gradient enters the divergence variation.
            dcorrection.divergence =
              sd.profile_correction_coefficient *
              (sd.profile_correction_weight[q] * dcorrection.divergence +
               sd.profile_correction_weight_gradient[q] * dcorrection.flux);
            dcorrection.flux *= sd.profile_correction_coefficient *
                                sd.profile_correction_weight[q];
            correction_flux_variation[j] = dcorrection.flux;
          }
          if (additional_flux)
            additional_momentum_variation[j] =
              sd.diffusive_flux_factor *
              (grad_u * (dM * grad_mu + dcorrection.flux));

          to_mult_by_phi_phi_i[j] = bdf_c0 * phi_phi[j] +
                                    u_conv * grad_phi_phi[j] +
                                    conservative * phi_phi[j] * div_u;

          if constexpr (BaseType::with_stabilization)
          {
            supg_velocity_variation[j] = sd.diffusive_flux_factor * inv_rho *
                                           (dM * grad_mu + dcorrection.flux) +
                                         sd.diffusive_flux_factor *
                                           supg_dinvrho_dphi * phi_phi[j] *
                                           phase_flux;

            strong_residual_momentum_variation[j] =
              phi_phi[j] * strong_residual_momentum_variation_phi_phi -
              2. * detadphi * (sym_grad_u * grad_phi_phi[j]);
            if (additional_flux)
              strong_residual_momentum_variation[j] +=
                additional_momentum_variation[j];
            if (sd.laplace_beltrami)
              strong_residual_momentum_variation[j] -=
                CHNSSurfaceTension::force_variation(grad_phi,
                                                    sd.tracer_hessians[q],
                                                    grad_phi_phi[j],
                                                    sd.hessian_shape_phi[q][j],
                                                    sd.surface_tension,
                                                    lb_weight,
                                                    lb_weight_derivative *
                                                      phi_phi[j]);
            pspg_residual_variation[j] =
              inv_rho * strong_residual_momentum_variation[j] +
              dinvrho_dphi * phi_phi[j] * strong_residual_momentum;
          }

          if constexpr (BaseType::with_tracer_stabilization)
          {
            strong_residual_tracer_variation[j] =
              to_mult_by_phi_phi_i[j] - dcorrection.divergence;
            if (sd.variable_mobility)
              strong_residual_tracer_variation[j] -=
                dM * sd.potential_laplacians[q] +
                mobility_gradient_variation_j(j) * grad_mu;
          }
        }

        // Variations w.r.t. potential
        for (const unsigned int j : sd.potential_dofs)
        {
          const auto &grad_phi_mu_j = grad_phi_mu[j];

          to_mult_by_phi_u_i_potential[j] =
            diffusive_flux_factor * grad_u * grad_phi_mu_j +
            k * phi * grad_phi_mu_j;

          if constexpr (BaseType::with_stabilization)
          {
            supg_velocity_variation[j] =
              diffusive_flux_factor * inv_rho * grad_phi_mu_j;

            strong_residual_momentum_variation[j] =
              to_mult_by_phi_u_i_potential[j];
            pspg_residual_variation[j] =
              inv_rho * strong_residual_momentum_variation[j];
          }

          if constexpr (BaseType::with_tracer_stabilization)
          {
            strong_residual_tracer_variation[j] =
              -mobility * laplacian_phi_mu[j];
            if (sd.variable_mobility)
              strong_residual_tracer_variation[j] -=
                sd.mobility_gradient[q] * grad_phi_mu_j;
          }
        }

        // Variations w.r.t. mesh position, for the position dofs
        if constexpr (BaseType::with_moving_mesh)
          for (const unsigned int j : sd.position_dofs)
          {
            const auto  &phi_x_j     = (*phi_x)[j];
            const auto  &G           = (*grad_phi_x_moving)[j];
            const auto   transpose_G = transpose(G);
            const double trG         = trace(G);

            const auto   grad_u_x_G_j = grad_u * G;
            const auto   dgrad_phi_x  = -(transpose_G * grad_phi);
            const double dM_x =
              sd.variable_mobility ?
                sd.mobility_evaluation[q].derivative_wrt_tracer_gradient *
                  dgrad_phi_x :
                0.;

            Tensor<2, dim> dhess_phi_x;
            if ((BaseType::with_tracer_stabilization &&
                 (sd.gradient_dependent_mobility ||
                  !sd.profile_correction_flux.empty())) ||
                (sd.laplace_beltrami && BaseType::with_stabilization))
            {
              const auto &H = sd.tracer_hessians[q];
              const auto &K = (*hessian_phi_x_moving)[j];
              dhess_phi_x   = -(transpose_G * H + H * G);
              for (unsigned int a = 0; a < dim; ++a)
                for (unsigned int b = 0; b < dim; ++b)
                  for (unsigned int c = 0; c < dim; ++c)
                    dhess_phi_x[a][b] -= grad_phi[c] * K[c][a][b];
            }
            CahnHilliard::ProfileCorrection<dim> dcorrection_x;
            if (!sd.profile_correction_flux.empty())
            {
              dcorrection_x =
                correction.variation(0., dgrad_phi_x, dhess_phi_x);
              // The strain scaling is not available on moving meshes:
              // ratio 1.
              dcorrection_x.flux *= sd.profile_correction_coefficient;
              dcorrection_x.divergence *= sd.profile_correction_coefficient;
            }

            p_x_tr_G_j[j] = p * trG;

            /**
             * Weak laplacian-like products (e.g., grad_phi_mu \cdot grad_phi in
             * the potential equation) vary like this with the mesh position:
             *
             * delta_x_j ((grad_phi_mu \cdot grad_phi) * dx) =
             *   (-G_j^T * grad_phi_mu) * grad_phi + grad_phi_mu * (-G_j^T *
             *   grad_phi)
             *     + (grad_phi_mu * grad_phi) * trace(G_j),
             *
             * which can be written as
             *   grad_phi_mu * ((-G_j - G_j^T + trace(G_j) * I) * grad_phi
             * = grad_phi_mu * ((- 2*sym(G_j) + trace(G_j) * I) * grad_phi.
             *
             * The quantity below is the one in parentheses.
             */
            const Tensor<2, dim> val =
              trG * identity_tensor - 2. * symmetrize(G);

            // The correction is evaluated on the current physical mesh.
            // Differentiate its flux, the test gradient and the volume measure.
            // Variation of momentum
            to_mult_by_phi_u_i_moving_mesh[j] =
              momentum_partial_residual * trG +
              rho * (grad_u * (-bdf_c0 * phi_x_j - G * u_conv)) -
              k * phi * transpose_G * grad_mu +
              diffusive_flux_factor * grad_u * val * grad_mu +
              sd.diffusive_flux_factor * dM_x * (grad_u * grad_mu) -
              rho * (sd.body_force_gradients[q] * phi_x_j);
            Tensor<1, dim> weak_correction_x;
            if (!sd.profile_correction_flux.empty())
            {
              weak_correction_x = dcorrection_x.flux +
                                  trG * sd.profile_correction_flux[q] -
                                  G * sd.profile_correction_flux[q];
              to_mult_by_phi_u_i_moving_mesh[j] +=
                sd.diffusive_flux_factor * (grad_u * weak_correction_x);
            }

            to_mult_by_grad_phi_u_i_moving_mesh[j] =
              p * transpose_G +
              2. * eta *
                (sym_grad_u * (trG * identity_tensor - transpose_G) -
                 symmetrize(grad_u_x_G_j));

            // Variation of continuity
            to_mult_by_phi_p_i_moving_mesh[j] =
              trace(grad_u_x_G_j) + (-div_u + source_p) * trG;

            // Variation of tracer
            to_mult_by_phi_phi_i_moving_mesh[j] =
              phi_partial_residual * trG - bdf_c0 * (phi_x_j * grad_phi) -
              u_conv * (transpose_G * grad_phi);

            to_mult_by_grad_phi_phi_i_moving_mesh[j] =
              mobility * (val * grad_mu) + dM_x * grad_mu + weak_correction_x;

            // Variation of potential
            to_mult_by_phi_mu_i_moving_mesh[j] = mu_partial_residual * trG;

            to_mult_by_grad_phi_mu_i_moving_mesh[j] =
              -sigma_tilde_times_eps * (val * grad_phi);

#if defined(WITH_GRADIENT_OF_SOURCE_TERMS)
            to_mult_by_phi_u_i_moving_mesh[j] +=
              (*grad_source_term_velocity) * phi_x_j;
            to_mult_by_phi_p_i_moving_mesh[j] +=
              (*grad_source_pressure) * phi_x_j;
            to_mult_by_phi_phi_i_moving_mesh[j] +=
              (*grad_source_tracer) * phi_x_j;
            to_mult_by_phi_mu_i_moving_mesh[j] +=
              (*grad_source_potential) * phi_x_j;
#endif

            // x-variation of the SUPG/PSPG strong residuals (frozen tau).
            // Gradients transform as grad -> grad - G^T grad, the velocity
            // gradient as grad_u -> grad_u - grad_u G, and the ALE convective
            // velocity as u_conv -> u_conv - bdf_c0 phi_x.
            if constexpr (BaseType::with_ale_stabilization)
            {
              const auto du_conv_dx   = -bdf_c0 * phi_x_j;
              const auto dgrad_u_dx   = -grad_u_x_G_j; // -(grad_u * G)
              const auto dgrad_mu_dx  = -(transpose_G * grad_mu);
              const auto dgrad_phi_dx = -(transpose_G * grad_phi);

              trace_grad_phi_x_moving[j] = trG;

              // (u_conv . grad) v varies with both u_conv and grad(v):
              // grad(v) du_conv_dx - (grad(v) G) u_conv = grad(v) w_j. The
              // SUPG velocity of the momentum equation also varies through
              // the phase flux.
              supg_velocity_x_variation[j] = du_conv_dx - G * u_conv;
              if constexpr (BaseType::with_stabilization)
                momentum_supg_velocity_x_variation[j] =
                  du_conv_dx + diffusive_flux_factor * inv_rho * dgrad_mu_dx +
                  sd.diffusive_flux_factor * inv_rho *
                    (dM_x * grad_mu + dcorrection_x.flux) -
                  G * supg_velocity;

              // Variation of the momentum stabilization term w.r.t. position
              if constexpr (BaseType::with_stabilization)
              {
                const auto &H          = sd.present_velocity_hessians[q];
                const auto &K          = (*hessian_phi_x_moving)[j];
                const auto  dgrad_p_dx = -(transpose_G * grad_p);

                grad_phi_x_moving_times_residual[j] =
                  G * strong_residual_momentum;

                // d(lap_u + grad_div_u)/dx_j, with H[c][i][k] = d^2 u_c.
                // Here dx_j is the scalar mesh DoF coefficient, not a spatial
                // coordinate: this directional variation is still a vector.
                Tensor<1, dim> dlap_plus_graddiv_u_dx;
                for (unsigned int c = 0; c < dim; ++c)
                  for (unsigned int i = 0; i < dim; ++i)
                    for (unsigned int k = 0; k < dim; ++k)
                    {
                      double dH = 0.;
                      for (unsigned int m = 0; m < dim; ++m)
                        dH -= G[m][i] * H[c][m][k] + G[m][k] * H[c][i][m] +
                              K[m][i][k] * grad_u[c][m];
                      if (i == k)
                        dlap_plus_graddiv_u_dx[c] += dH;
                      if (i == c)
                        dlap_plus_graddiv_u_dx[k] += dH;
                    }

                const auto dsym_grad_u_dx = symmetrize(dgrad_u_dx);
                const auto dviscous_divergence_dx =
                  eta * dlap_plus_graddiv_u_dx +
                  2. * detadphi *
                    (dsym_grad_u_dx * grad_phi + sym_grad_u * dgrad_phi_dx);

                auto ddiffusive_flux_dx =
                  diffusive_flux_factor *
                    (dgrad_u_dx * grad_mu + grad_u * dgrad_mu_dx) +
                  sd.diffusive_flux_factor * dM_x * (grad_u * grad_mu);
                if (!sd.profile_correction_flux.empty())
                  ddiffusive_flux_dx +=
                    sd.diffusive_flux_factor *
                    (dgrad_u_dx * sd.profile_correction_flux[q] +
                     grad_u * dcorrection_x.flux);
                auto dcapillary_dx = k * phi * dgrad_mu_dx;
                if (sd.laplace_beltrami)
                  dcapillary_dx -= CHNSSurfaceTension::force_variation(
                    grad_phi,
                    sd.tracer_hessians[q],
                    dgrad_phi_dx,
                    dhess_phi_x,
                    sd.surface_tension,
                    CHNSSurfaceTension::weight(
                      phi, sd.laplace_beltrami_weight_exponent));

                strong_residual_momentum_x_variation[j] =
                  rho * (dgrad_u_dx * u_conv + grad_u * du_conv_dx) +
                  dgrad_p_dx + ddiffusive_flux_dx + dcapillary_dx -
                  dviscous_divergence_dx -
                  rho * (sd.body_force_gradients[q] * phi_x_j);
#if defined(WITH_GRADIENT_OF_SOURCE_TERMS)
                strong_residual_momentum_x_variation[j] +=
                  (*grad_source_term_velocity) * phi_x_j;
#endif
              }

              // Variation of the tracer stabilization term w.r.t. position
              if constexpr (BaseType::with_tracer_stabilization)
              {
                const auto &h = sd.potential_hessians[q];
                const auto &K = (*hessian_phi_x_moving)[j];

                // d(laplacian mu)/dx_j = trace of the scalar hessian variation.
                double dlap_mu_dx = 0.;
                for (unsigned int i = 0; i < dim; ++i)
                  for (unsigned int k = 0; k < dim; ++k)
                    dlap_mu_dx -= G[k][i] * h[k][i] + G[k][i] * h[i][k] +
                                  K[k][i][i] * grad_mu[k];

                strong_residual_tracer_x_variation[j] = du_conv_dx * grad_phi +
                                                        u_conv * dgrad_phi_dx -
                                                        mobility * dlap_mu_dx;
                strong_residual_tracer_x_variation[j] -=
                  dcorrection_x.divergence;
                if (sd.variable_mobility)
                {
                  const auto dgrad_M =
                    sd.mobility_gradient_variation(q,
                                                   0.,
                                                   Tensor<1, dim>(),
                                                   dgrad_u_dx,
                                                   dgrad_phi_dx,
                                                   dhess_phi_x);
                  strong_residual_tracer_x_variation[j] -=
                    dM_x * sd.potential_laplacians[q] + dgrad_M * grad_mu +
                    sd.mobility_gradient[q] * dgrad_mu_dx;
                }
#if defined(WITH_GRADIENT_OF_SOURCE_TERMS)
                strong_residual_tracer_x_variation[j] +=
                  (*grad_source_tracer) * phi_x_j;
#endif
              }
            }
          }

        /**
         * Assemble the local matrix, one equation at a time.
         */

        /**
         * Momentum equation
         */
        for (const unsigned int i : sd.velocity_dofs)
        {
          const unsigned int comp_i = sd.components[i];

          // Iterator to the current matrix row
          auto matrix_row = local_matrix[i];

          // Copied for the same aliasing reason as the quadrature point data
          const auto   phi_u_i          = phi_u[i];
          const auto   grad_phi_u_i     = grad_phi_u[i];
          const auto   sym_grad_phi_u_i = sym_grad_phi_u[i];
          const double div_phi_u_i      = div_phi_u[i];

          // Tracer columns: everything but phi_phi_j depends only on i
          tracer_variation_momentum_i =
            phi_u_i * to_mult_by_phi_u_i_phi_phi_j +
            2. * detadphi * scalar_product(sym_grad_phi_u_i, sym_grad_u);

          if constexpr (BaseType::with_stabilization)
          {
            supg_velocity_dot_grad_phi_u_i = grad_phi_u_i * supg_velocity;
            residual_dot_grad_phi_u_i = strong_residual_momentum * grad_phi_u_i;
            if constexpr (BaseType::with_moving_mesh)
              residual_dot_supg_velocity_dot_grad_phi_u_i =
                strong_residual_momentum * supg_velocity_dot_grad_phi_u_i;
          }

          [[maybe_unused]] const unsigned int c_i = comp_i - u_lower;

          /**
           * Products of a vector with phi_u_i, and with the SUPG test operator
           * grad_phi_u_i supg_velocity, and double contraction of a tensor with
           * grad_phi_u_i. For primitive shape functions (e.g., Lagrange),
           * phi_u_i = N_i e_{c_i} and grad_phi_u_i = e_{c_i} \otimes grad(N_i),
           * so only the c_i-th component (or row) of the vector (or tensor) is
           * needed.
           */
          const auto phi_u_i_dot = [&](const Tensor<1, dim> &v) {
            if constexpr (BaseType::with_lagrange)
              return phi_u_i[c_i] * v[c_i];
            else
              return phi_u_i * v;
          };

          [[maybe_unused]] const auto supg_velocity_dot_grad_phi_u_i_dot =
            [&](const Tensor<1, dim> &v) {
              if constexpr (BaseType::with_lagrange)
                return v[c_i] * supg_velocity_dot_grad_phi_u_i[c_i];
              else
                return v * supg_velocity_dot_grad_phi_u_i;
            };

          [[maybe_unused]] const auto grad_phi_u_i_contraction =
            [&](const Tensor<2, dim> &T) {
              if constexpr (BaseType::with_lagrange)
                return grad_phi_u_i[c_i] * T[c_i];
              else
                return scalar_product(grad_phi_u_i, T);
            };

          // Velocity columns. With the lagrange flag, they are
          // assembled separately below, by pairs of scalar shape functions.
          if constexpr (!BaseType::with_lagrange)
            for (const unsigned int j : sd.velocity_dofs)
            {
              double local_matrix_ij =
                phi_u_i * to_mult_by_phi_u_i_momentum[j] +
                2. * eta * scalar_product(sym_grad_phi_u_i, sym_grad_phi_u[j]) +
                gamma_grad_div * div_phi_u_i * div_phi_u[j];
              if (additional_flux)
                local_matrix_ij += phi_u_i * additional_momentum_variation[j];

              if constexpr (BaseType::with_stabilization)
                // SUPG stabilization : variation w.r.t. u, of the strong
                // residual and of the test operator
                local_matrix_ij +=
                  tau *
                  (strong_residual_momentum_variation[j] *
                     supg_velocity_dot_grad_phi_u_i +
                   residual_dot_grad_phi_u_i * supg_velocity_variation[j]);

              matrix_row[j] += local_matrix_ij * JxW_moving;
            }

          // Pressure columns
          for (const unsigned int j : sd.pressure_dofs)
          {
            double local_matrix_ij = -div_phi_u_i * phi_p[j];

            if constexpr (BaseType::with_stabilization)
              // SUPG stabilization : variation w.r.t. p
              local_matrix_ij += tau * supg_velocity_dot_grad_phi_u_i_dot(
                                         strong_residual_momentum_variation[j]);

            matrix_row[j] += local_matrix_ij * JxW_moving;
          }

          // Tracer columns
          for (const unsigned int j : sd.tracer_dofs)
          {
            double local_matrix_ij = phi_phi[j] * tracer_variation_momentum_i;
            if (sd.laplace_beltrami)
              local_matrix_ij += grad_phi_u_i_contraction(
                CHNSSurfaceTension::stress_variation(grad_phi,
                                                     grad_phi_phi[j],
                                                     sd.surface_tension,
                                                     lb_weight,
                                                     lb_weight_derivative *
                                                       phi_phi[j]));
            if (additional_flux)
              local_matrix_ij += phi_u_i_dot(additional_momentum_variation[j]);

            if constexpr (BaseType::with_stabilization)
              // SUPG stabilization : variation w.r.t. phi, of the strong
              // residual and of the test operator
              local_matrix_ij +=
                tau * (supg_velocity_dot_grad_phi_u_i_dot(
                         strong_residual_momentum_variation[j]) +
                       residual_dot_grad_phi_u_i * supg_velocity_variation[j]);

            matrix_row[j] += local_matrix_ij * JxW_moving;
          }

          // Potential columns
          for (const unsigned int j : sd.potential_dofs)
          {
            double local_matrix_ij =
              phi_u_i_dot(to_mult_by_phi_u_i_potential[j]);

            if constexpr (BaseType::with_stabilization)
              // SUPG stabilization : variation w.r.t. mu, of the strong
              // residual and of the test operator
              local_matrix_ij +=
                tau * (supg_velocity_dot_grad_phi_u_i_dot(
                         strong_residual_momentum_variation[j]) +
                       residual_dot_grad_phi_u_i * supg_velocity_variation[j]);

            matrix_row[j] += local_matrix_ij * JxW_moving;
          }

          // Position columns
          if constexpr (BaseType::with_moving_mesh)
            for (const unsigned int j : sd.position_dofs)
            {
              double local_matrix_ij =
                phi_u_i_dot(to_mult_by_phi_u_i_moving_mesh[j]) +
                -div_phi_u_i * p_x_tr_G_j[j] +
                grad_phi_u_i_contraction(
                  to_mult_by_grad_phi_u_i_moving_mesh[j]);

              if (sd.laplace_beltrami)
              {
                const auto &G = (*grad_phi_x_moving)[j];
                const auto  T = CHNSSurfaceTension::stress(grad_phi,
                                                          sd.surface_tension,
                                                          lb_weight);
                local_matrix_ij += grad_phi_u_i_contraction(
                  CHNSSurfaceTension::stress_variation(grad_phi,
                                                       -(transpose(G) *
                                                         grad_phi),
                                                       sd.surface_tension,
                                                       lb_weight) +
                  trace(G) * T - T * transpose(G));
              }

              // SUPG : variation w.r.t. mesh position (frozen tau). The trace
              // term accounts for the variation of JxW_moving, which multiplies
              // local_matrix_ij below. With r the strong residual,
              // r . (grad_phi_u_i w_j) is computed as (r grad_phi_u_i) . w_j.
              if constexpr (BaseType::with_stabilization)
                local_matrix_ij +=
                  tau * (supg_velocity_dot_grad_phi_u_i_dot(
                           strong_residual_momentum_x_variation[j]) +
                         residual_dot_grad_phi_u_i *
                           momentum_supg_velocity_x_variation[j] +
                         residual_dot_supg_velocity_dot_grad_phi_u_i *
                           trace_grad_phi_x_moving[j]);

              matrix_row[j] += local_matrix_ij * JxW_moving;
            }
        }

        /**
         * Momentum equation, velocity columns, with the lagrange flag: for a
         * velocity space made of dim copies of the same scalar element, with
         * shape functions phi_u = N e_c, this rearranges the tensor forms of
         * the velocity columns above (reference implementation). The block
         * coupling the velocity dofs of two scalar shape functions N_a and N_b
         * has the entries
         *
         *   A(N_a e_ci, N_b e_cj) = delta_{ci,cj} D_ab
         *                         + rho N_a N_b (grad_u)_{ci,cj}
         *                         + eta (grad N_a)_{cj} (grad N_b)_{ci}
         *                         + variable mobility and SUPG terms,
         *
         * where D_ab gathers the mass, convection and diffusive flux terms,
         * and the diagonal part of the viscous term. These are the same for
         * all components, and are computed once for each pair (a, b).
         */
        if constexpr (BaseType::with_lagrange)
          for (unsigned int a = 0; a < sd.n_velocity_nodes; ++a)
          {
            // N_a is read from the shape function of its first component
            const unsigned int            i_a = sd.velocity_node_dofs[a * dim];
            const double                  N_a = phi_u[i_a][0];
            const Tensor<1, dim>          grad_N_a = grad_phi_u[i_a][0];
            [[maybe_unused]] const double supg_velocity_dot_grad_N_a =
              grad_N_a * supg_velocity;

            for (unsigned int b = 0; b < sd.n_velocity_nodes; ++b)
            {
              const unsigned int    j_b      = sd.velocity_node_dofs[b * dim];
              const double          N_b      = phi_u[j_b][0];
              const Tensor<1, dim> &grad_N_b = grad_phi_u[j_b][0];

              const double diagonal_ab =
                N_a * (rho * (bdf_c0 * N_b + grad_N_b * u_conv) +
                       sd.diffusive_flux_factor * (grad_N_b * phase_flux)) +
                eta * (grad_N_a * grad_N_b);
              const double rho_N_a_N_b = rho * N_a * N_b;

              for (unsigned int ci = 0; ci < dim; ++ci)
              {
                auto matrix_row =
                  local_matrix[sd.velocity_node_dofs[a * dim + ci]];

                for (unsigned int cj = 0; cj < dim; ++cj)
                {
                  const unsigned int j = sd.velocity_node_dofs[b * dim + cj];

                  double local_matrix_ij =
                    rho_N_a_N_b * grad_u[ci][cj] +
                    eta * (grad_N_a[cj] * grad_N_b[ci]) +
                    gamma_grad_div * grad_N_a[ci] * grad_N_b[cj];
                  if (ci == cj)
                    local_matrix_ij += diagonal_ab;
                  if (additional_flux)
                    local_matrix_ij +=
                      N_a * additional_momentum_variation[j][ci];

                  if constexpr (BaseType::with_stabilization)
                    // SUPG stabilization : variation w.r.t. u, of the strong
                    // residual and of the test operator
                    local_matrix_ij +=
                      tau * (strong_residual_momentum_variation[j][ci] *
                               supg_velocity_dot_grad_N_a +
                             strong_residual_momentum[ci] *
                               (grad_N_a * supg_velocity_variation[j]));

                  matrix_row[j] += local_matrix_ij * JxW_moving;
                }
              }
            }
          }

        /**
         * Continuity equation
         */
        for (const unsigned int i : sd.pressure_dofs)
        {
          auto matrix_row = local_matrix[i];

          const double phi_p_i      = phi_p[i];
          const auto   grad_phi_p_i = grad_phi_p[i];

          if constexpr (BaseType::with_stabilization &&
                        BaseType::with_moving_mesh)
            residual_dot_grad_phi_p_i = strong_residual_momentum * grad_phi_p_i;

          // Velocity columns
          for (const unsigned int j : sd.velocity_dofs)
          {
            double local_matrix_ij = -phi_p_i * div_phi_u[j];

            if constexpr (BaseType::with_stabilization)
              // PSPG stabilization : variation w.r.t. u
              local_matrix_ij -=
                tau * (pspg_residual_variation[j] * grad_phi_p_i);

            matrix_row[j] += local_matrix_ij * JxW_moving;
          }

          // Pressure, tracer and potential columns: PSPG stabilization only
          if constexpr (BaseType::with_stabilization)
          {
            const auto add_pspg_variation =
              [&](const std::vector<unsigned int> &dofs) {
                for (const unsigned int j : dofs)
                {
                  const double local_matrix_ij =
                    -tau * (pspg_residual_variation[j] * grad_phi_p_i);
                  matrix_row[j] += local_matrix_ij * JxW_moving;
                }
              };
            add_pspg_variation(sd.pressure_dofs);
            add_pspg_variation(sd.tracer_dofs);
            add_pspg_variation(sd.potential_dofs);
          }

          // Position columns
          if constexpr (BaseType::with_moving_mesh)
            for (const unsigned int j : sd.position_dofs)
            {
              double local_matrix_ij =
                phi_p_i * to_mult_by_phi_p_i_moving_mesh[j];

              // PSPG : variation w.r.t. mesh position (frozen tau).
              if constexpr (BaseType::with_stabilization)
              {
                // d(grad_phi_p_i)/dx_j = -(G^T grad_phi_p_i), and
                // r . (G^T grad_phi_p_i) = grad_phi_p_i . (G r).
                // Density depends on the tracer coefficients, held fixed
                // in position columns; its tracer variation is above.
                local_matrix_ij -=
                  tau * inv_rho *
                  (grad_phi_p_i * (strong_residual_momentum_x_variation[j] -
                                   grad_phi_x_moving_times_residual[j]) +
                   residual_dot_grad_phi_p_i * trace_grad_phi_x_moving[j]);
              }

              matrix_row[j] += local_matrix_ij * JxW_moving;
            }
        }

        /**
         * Tracer equation
         */
        for (const unsigned int i : sd.tracer_dofs)
        {
          auto matrix_row = local_matrix[i];

          const double phi_phi_i      = phi_phi[i];
          const auto   grad_phi_phi_i = grad_phi_phi[i];

          // Variation of the diffusive flux through the mobility
          [[maybe_unused]] const double grad_mu_dot_grad_phi_phi_i =
            grad_mu * grad_phi_phi_i;

          if constexpr (BaseType::with_tracer_stabilization)
          {
            u_conv_dot_grad_phi_phi_i = u_conv * grad_phi_phi_i;
            residual_tracer_dot_grad_phi_phi_i =
              strong_residual_tracer * grad_phi_phi_i;
          }

          // Velocity columns
          for (const unsigned int j : sd.velocity_dofs)
          {
            double local_matrix_ij = phi_phi_i * phi_u_j_x_grad_phi[j];
            if (sd.variable_mobility)
              local_matrix_ij +=
                mobility_variation[j] * grad_mu_dot_grad_phi_phi_i;

            if constexpr (BaseType::with_tracer_stabilization)
              // Tracer SUPG stabilization : variation w.r.t. u
              local_matrix_ij +=
                tau_tracer * (strong_residual_tracer_variation[j] *
                                u_conv_dot_grad_phi_phi_i +
                              residual_tracer_dot_grad_phi_phi_i * phi_u[j]);

            matrix_row[j] += local_matrix_ij * JxW_moving;
          }

          // Tracer columns
          for (const unsigned int j : sd.tracer_dofs)
          {
            double local_matrix_ij = phi_phi_i * to_mult_by_phi_phi_i[j];
            if (sd.variable_mobility)
              local_matrix_ij +=
                mobility_variation[j] * grad_mu_dot_grad_phi_phi_i;
            if (!sd.profile_correction_flux.empty())
              local_matrix_ij += correction_flux_variation[j] * grad_phi_phi_i;

            if constexpr (BaseType::with_tracer_stabilization)
              // Tracer SUPG stabilization : variation w.r.t. phi
              local_matrix_ij +=
                tau_tracer * (strong_residual_tracer_variation[j] *
                              u_conv_dot_grad_phi_phi_i);

            matrix_row[j] += local_matrix_ij * JxW_moving;
          }

          // Potential columns
          for (const unsigned int j : sd.potential_dofs)
          {
            double local_matrix_ij =
              mobility * (grad_phi_mu[j] * grad_phi_phi_i);

            if constexpr (BaseType::with_tracer_stabilization)
              // Tracer SUPG stabilization : variation w.r.t. mu
              local_matrix_ij +=
                tau_tracer * (strong_residual_tracer_variation[j] *
                              u_conv_dot_grad_phi_phi_i);

            matrix_row[j] += local_matrix_ij * JxW_moving;
          }

          // Position columns
          if constexpr (BaseType::with_moving_mesh)
            for (const unsigned int j : sd.position_dofs)
            {
              double local_matrix_ij =
                phi_phi_i * to_mult_by_phi_phi_i_moving_mesh[j] +
                grad_phi_phi_i * to_mult_by_grad_phi_phi_i_moving_mesh[j];

              // Tracer-SUPG : variation w.r.t. mesh position (frozen tau).
              if constexpr (BaseType::with_tracer_stabilization)
                local_matrix_ij +=
                  tau_tracer *
                  (u_conv_dot_grad_phi_phi_i *
                     strong_residual_tracer_x_variation[j] +
                   strong_residual_tracer *
                     (grad_phi_phi_i * supg_velocity_x_variation[j] +
                      u_conv_dot_grad_phi_phi_i * trace_grad_phi_x_moving[j]));

              matrix_row[j] += local_matrix_ij * JxW_moving;
            }
        }

        /**
         * Potential equation
         */
        for (const unsigned int i : sd.potential_dofs)
        {
          auto matrix_row = local_matrix[i];

          const double phi_mu_i      = phi_mu[i];
          const auto   grad_phi_mu_i = grad_phi_mu[i];

          // Potential columns (mass)
          for (const unsigned int j : sd.potential_dofs)
          {
            const double local_matrix_ij = phi_mu_i * phi_mu[j];
            matrix_row[j] += local_matrix_ij * JxW_moving;
          }

          // Tracer columns
          for (const unsigned int j : sd.tracer_dofs)
          {
            const double local_matrix_ij =
              -double_well_derivative * phi_mu_i * phi_phi[j] -
              sigma_tilde_times_eps * (grad_phi_mu_i * grad_phi_phi[j]);
            matrix_row[j] += local_matrix_ij * JxW_moving;
          }

          // Position columns
          if constexpr (BaseType::with_moving_mesh)
            for (const unsigned int j : sd.position_dofs)
            {
              const double local_matrix_ij =
                phi_mu_i * to_mult_by_phi_mu_i_moving_mesh[j] +
                grad_phi_mu_i * to_mult_by_grad_phi_mu_i_moving_mesh[j];
              matrix_row[j] += local_matrix_ij * JxW_moving;
            }
        }
      }

      if constexpr (BaseType::with_enlarged)
        assemble_psi_equation_matrix<dim, BaseType::with_moving_mesh>(
          this->ordering, this->coupling_table, sd, local_matrix);
    }
  } // namespace IncompressibleCHNS
} // namespace Assembly

// Explicit instantiations
#include "incompressible_chns_assemblers.inst"
