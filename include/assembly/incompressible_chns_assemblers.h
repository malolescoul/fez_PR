#ifndef INCOMPRESSIBLE_CHNS_ASSEMBLERS_H
#define INCOMPRESSIBLE_CHNS_ASSEMBLERS_H

#include <assembly/assembler.h>
#include <boundary_conditions.h>
#include <chns_surface_tension.h>
#include <components_ordering.h>
#include <deal.II/base/table.h>
#include <deal.II/base/tensor.h>
#include <parameter_reader.h>

#include <cmath>
#include <type_traits>

namespace Assembly
{
  /**
   * A namespace gathering the assembly routines for the (quasi-)incompressible
   * Cahn-Hilliard Navier-Stokes models.
   */
  namespace IncompressibleCHNS
  {
    /**
     * These flags are used to specify which terms to assemble in addition to
     * the base incompressible CHNS system.
     */
    enum AssemblyFlags : unsigned int
    {
      /**
       * Assemble the incompressible CHNS system without any stabilization.
       */
      chns = 0,

      /**
       * Add SUPG/PSPG stabilization forms for the Navier-Stokes equations.
       */
      stabilization = 1 << 0,

      /**
       * Add SUPG stabilization form for the phase tracer equation.
       */
      tracer_stabilization = 1 << 1,

      /**
       * Account for moving mesh contributions (ALE).
       */
      moving_mesh = 1 << 2,

      /**
       * Assemble the enlarged (psi) tracer Helmholtz reconstruction. Implies
       * moving_mesh (the enlarged solver is ALE only).
       */
      enlarged = 1 << 3,

      /**
       * Optimize assembly for primitive velocity shape functions, whose
       * velocity space is dim copies of the same scalar space (e.g., Lagrange
       * elements): each shape function is a scalar shape function N times a
       * unit vector e_c. The momentum equation is then assembled with the
       * corresponding scalar forms, e.g., phi_u_i . v = N_i v[c_i], instead of
       * the tensor forms, and its velocity-velocity block by pairs of scalar
       * shape functions.
       */
      lagrange = 1 << 4
    };

    /* ---------- Enlarged (psi) tracer Helmholtz reconstruction ----------
     *
     * The enlarged tracer psi is a widened phase marker reconstructed by the
     * Helmholtz equation
     *
     *     psi - L^2 lap(psi) = phi + mu_correction,
     *
     * with L the widening length scale (precomputed as scratch.psi_length_scale
     * _sq). The optional mu-correction localizes a chemical-potential term near
     * the interface. These forms are templated on the ScratchData so they can
     * be reused both by the full CHNS solver (phi a finite-element unknown,
     * field mode) and, later, by the elasticity presolver (phi an analytic
     * function, function mode). The sign convention matches the rest of the
     * CHNS assembler: the rhs holds the negative residual and the matrix the
     * residual Jacobian.
     */

    // Smooth band weight (1 - phi^2)^2 keeping the mu-correction localized near
    // the diffuse interface, and its derivative w.r.t. phi.
    inline double psi_mu_correction_eta(const double tracer_value)
    {
      const double band = 1. - tracer_value * tracer_value;
      return band * band;
    }
    inline double psi_mu_correction_eta_jacobian(const double tracer_value)
    {
      const double band = 1. - tracer_value * tracer_value;
      return -4. * tracer_value * band;
    }

    // Coefficient of the optional chemical-potential correction.
    inline double
    compute_psi_mu_correction_prefactor(const double psi_mu_correction_factor,
                                        const double sigma_tilde,
                                        const double epsilon,
                                        const double length_scale_sq)
    {
      if (std::abs(psi_mu_correction_factor) < 1e-14)
        return 0.;
      return psi_mu_correction_factor * length_scale_sq /
             (epsilon * sigma_tilde);
    }

    template <int dim, typename ScratchData, typename VectorType>
    inline void assemble_psi_equation_rhs(const ComponentOrdering &ordering,
                                          const ScratchData       &scratch,
                                          VectorType              &local_rhs)
    {
      const double length_scale_sq = scratch.psi_length_scale_sq;
      const double correction_prefactor =
        compute_psi_mu_correction_prefactor(scratch.psi_mu_correction_factor,
                                            scratch.sigma_tilde,
                                            scratch.epsilon,
                                            length_scale_sq);

      for (unsigned int q = 0; q < scratch.n_q_points; ++q)
        for (unsigned int i = 0; i < scratch.dofs_per_cell; ++i)
        {
          if (!ordering.is_psi(scratch.components[i]))
            continue;

          const double psi_mu_correction =
            correction_prefactor *
            psi_mu_correction_eta(scratch.tracer_values[q]) *
            scratch.potential_values[q];

          const double residual_i =
            scratch.shape_psi[q][i] *
              (scratch.psi_values[q] - scratch.tracer_values[q] +
               scratch.source_term_psi[q] - psi_mu_correction) +
            length_scale_sq *
              dealii::scalar_product(scratch.grad_shape_psi[q][i],
                                     scratch.psi_gradients[q]);

          local_rhs(i) -= residual_i * scratch.JxW_moving[q];
        }
    }

    template <int  dim,
              bool with_moving_mesh,
              typename ScratchData,
              typename MatrixType>
    inline void assemble_psi_equation_matrix(
      const ComponentOrdering                            &ordering,
      const dealii::Table<2, dealii::DoFTools::Coupling> &coupling_table,
      const ScratchData                                  &scratch,
      MatrixType                                         &local_matrix)
    {
      using namespace dealii;
      const double length_scale_sq = scratch.psi_length_scale_sq;
      const double correction_prefactor =
        compute_psi_mu_correction_prefactor(scratch.psi_mu_correction_factor,
                                            scratch.sigma_tilde,
                                            scratch.epsilon,
                                            length_scale_sq);

      for (unsigned int q = 0; q < scratch.n_q_points; ++q)
        for (unsigned int i = 0; i < scratch.dofs_per_cell; ++i)
        {
          if (!ordering.is_psi(scratch.components[i]))
            continue;

          const double          phi_i  = scratch.shape_psi[q][i];
          const Tensor<1, dim> &grad_i = scratch.grad_shape_psi[q][i];
          const double          eta_weight =
            psi_mu_correction_eta(scratch.tracer_values[q]);
          const double eta_weight_jacobian =
            psi_mu_correction_eta_jacobian(scratch.tracer_values[q]);
          const double psi_mu_correction =
            correction_prefactor * eta_weight * scratch.potential_values[q];

          for (unsigned int j = 0; j < scratch.dofs_per_cell; ++j)
          {
            if (coupling_table[scratch.components[i]][scratch.components[j]] !=
                DoFTools::always)
              continue;

            const unsigned int comp_j          = scratch.components[j];
            double             local_matrix_ij = 0.;

            if (ordering.is_psi(comp_j))
            {
              local_matrix_ij += phi_i * scratch.shape_psi[q][j];
              local_matrix_ij +=
                length_scale_sq *
                scalar_product(grad_i, scratch.grad_shape_psi[q][j]);
            }

            if (ordering.is_tracer(comp_j))
              local_matrix_ij -=
                phi_i *
                (scratch.shape_phi[q][j] +
                 correction_prefactor * eta_weight_jacobian *
                   scratch.potential_values[q] * scratch.shape_phi[q][j]);

            if (ordering.is_potential(comp_j))
              local_matrix_ij -= phi_i * correction_prefactor * eta_weight *
                                 scratch.shape_mu[q][j];

            if constexpr (with_moving_mesh)
              if (ordering.is_position(comp_j))
              {
                // Mesh-position (x) variation of the psi residual. Field values
                // do not transform, so the value term only picks up the JxW
                // trace; the Helmholtz gradient term varies as a weak laplacian
                // (gradients transform as grad -> grad - G^T grad). The MMS
                // source also varies with the physical quadrature point.
                const Tensor<2, dim> &G   = scratch.grad_phi_x_moving[q][j];
                const double          trG = trace(G);

                local_matrix_ij +=
                  phi_i *
                  (scratch.psi_values[q] - scratch.tracer_values[q] +
                   scratch.source_term_psi[q] - psi_mu_correction) *
                  trG;

                local_matrix_ij +=
                  phi_i * (scratch.grad_source_psi[q] * scratch.phi_x[q][j]);

                const Tensor<1, dim> dgrad_i = -transpose(G) * grad_i;
                const Tensor<1, dim> dgrad_psi =
                  -transpose(G) * scratch.psi_gradients[q];
                local_matrix_ij +=
                  length_scale_sq *
                  (scalar_product(dgrad_i, scratch.psi_gradients[q]) +
                   scalar_product(grad_i, dgrad_psi) +
                   scalar_product(grad_i, scratch.psi_gradients[q]) * trG);
              }

            local_matrix(i, j) += local_matrix_ij * scratch.JxW_moving[q];
          }
        }
    }

    /**
     * Create the volume and relevant boundary assemblers, and store them as
     * unique pointers in @p assemblers.
     */
    template <int dim,
              typename ScratchData,
              typename CopyData,
              bool with_moving_mesh,
              bool with_enlarged = false>
    void setup_assemblers(
      const ParameterReader<dim>         &param,
      const ComponentOrdering            &ordering,
      const Table<2, DoFTools::Coupling> &coupling_table,
      std::vector<std::unique_ptr<AssemblerBase<ScratchData, CopyData>>>
        &assemblers);

    /**
     * Abstract base class for the incompressible CHNS forms.
     */
    template <typename ScratchData,
              typename CopyData,
              unsigned int assembly_flags>
    class Base : public AssemblerBase<ScratchData, CopyData>
    {
    public:
      /**
       * Constructor
       */
      Base(const ComponentOrdering &ordering)
        : ordering(ordering)
      {}

    public:
      static constexpr bool with_stabilization =
        (assembly_flags & stabilization) != 0;
      static constexpr bool with_tracer_stabilization =
        (assembly_flags & tracer_stabilization) != 0;
      static constexpr bool with_enlarged = (assembly_flags & enlarged) != 0;
      static constexpr bool with_moving_mesh =
        (assembly_flags & moving_mesh) != 0;
      static constexpr bool with_ale_stabilization =
        with_moving_mesh && (with_stabilization || with_tracer_stabilization);
      static constexpr bool with_lagrange = (assembly_flags & lagrange) != 0;

      const ComponentOrdering &ordering;
    };

    /**
     * Assembler for the incompressible CHNS system in the volume.
     *
     * TODO: Add expression of the weak form.
     *
     * Without the "lagrange" flag, the matrix is assembled by writing the
     * momentum equation with the tensor forms of the vector-valued velocity
     * shape functions, e.g., phi_u_i * v and 2 * eta * sym_grad(phi_u_i) :
     * sym_grad(phi_u_j), as in the deal.II tutorials. This is very readable,
     * but not the most efficient, since the shape functions in phi_u_i are
     * nonzero for only one component, and a lot of trivial zero computations
     * are thus performed.
     *
     * With "lagrange", this property is used to optimize assembly: dot products
     * and double contractions are rewritten in terms of scalar shape functions,
     * and the velocity-velocity block is assembled by pairs of scalar shape
     * functions. This is only possible if the velocity finite element space is
     * made of dim copies of the same scalar element.
     */
    template <int dim,
              typename ScratchData,
              typename CopyData,
              unsigned int assembly_flags = chns>
    class VolumeAssembler : public Base<ScratchData, CopyData, assembly_flags>
    {
      using BaseType = Base<ScratchData, CopyData, assembly_flags>;

    public:
      VolumeAssembler(const ComponentOrdering            &ordering,
                      const Table<2, DoFTools::Coupling> &coupling_table)
        : Base<ScratchData, CopyData, assembly_flags>(ordering)
        , coupling_table(coupling_table)
      {}

      /**
       * Assemble local matrix.
       */
      virtual void assemble_matrix(const ScratchData &scratch_data,
                                   CopyData          &copy_data) const override;

      /**
       * Assemble local right-hand side vector.
       */
      virtual void assemble_rhs(const ScratchData &scratch_data,
                                CopyData          &copy_data) const override;

    public:
      const Table<2, DoFTools::Coupling> &coupling_table;
    };
    /** Boundary traction associated with the diffuse geometric stress.
     * Together with -int T:grad(v), this represents div(T) without adding
     * artificial capillary forces at the domain cut. Existing velocity/phase
     * boundary conditions still determine the contact geometry.
     */
    template <int dim, typename ScratchData, typename CopyData>
    class CapillaryBoundaryAssembler
      : public AssemblerBase<ScratchData, CopyData>
    {
    public:
      void assemble_rhs(const ScratchData &sd, CopyData &cd) const override
      {
        if (!cd.cell_is_at_boundary)
          return;
        auto &rhs = cd.local_rhs(sd.active_fe_index);
        for (unsigned f = 0; f < sd.n_faces; ++f)
          if (sd.face_at_boundary[f])
            for (unsigned q = 0; q < sd.n_faces_q_points; ++q)
            {
              const auto traction = CHNSSurfaceTension::stress(
                                      sd.face_tracer_gradients[f][q],
                                      sd.surface_tension,
                                      CHNSSurfaceTension::weight(
                                        sd.face_tracer_values[f][q],
                                        sd.laplace_beltrami_weight_exponent)) *
                                    sd.face_normals_moving[f][q];
              for (unsigned i = 0; i < sd.dofs_per_cell; ++i)
                rhs(i) += (sd.phi_u_face[f][q][i] * traction) *
                          sd.face_JxW_moving[f][q];
            }
      }
      void assemble_matrix(const ScratchData &sd, CopyData &cd) const override
      {
        if (!cd.cell_is_at_boundary)
          return;
        auto &matrix = cd.local_matrix(sd.active_fe_index);
        for (unsigned f = 0; f < sd.n_faces; ++f)
          if (sd.face_at_boundary[f])
            for (unsigned q = 0; q < sd.n_faces_q_points; ++q)
            {
              const auto        &g     = sd.face_tracer_gradients[f][q];
              const auto        &n     = sd.face_normals_moving[f][q];
              const double       phi_f = sd.face_tracer_values[f][q];
              const unsigned int m     = sd.laplace_beltrami_weight_exponent;
              const double       c     = CHNSSurfaceTension::weight(phi_f, m);
              const double dc = CHNSSurfaceTension::weight_derivative(phi_f, m);
              const auto   T =
                CHNSSurfaceTension::stress(g, sd.surface_tension, c);
              for (unsigned j = 0; j < sd.dofs_per_cell; ++j)
              {
                auto           dg = sd.grad_shape_phi_face[f][q][j];
                Tensor<1, dim> dn_measure;
                if constexpr (ScratchData::enable_pseudo_solid)
                {
                  const auto G =
                    sd.grad_phi_x_face[f][q][j] *
                    invert(sd.present_face_position_gradient[f][q]);
                  dg -= transpose(G) * g;
                  dn_measure = trace(G) * n - transpose(G) * n;
                }
                const auto dt = CHNSSurfaceTension::stress_variation(
                                  g,
                                  dg,
                                  sd.surface_tension,
                                  c,
                                  dc * sd.shape_phi_face[f][q][j]) *
                                  n +
                                T * dn_measure;
                for (unsigned i = 0; i < sd.dofs_per_cell; ++i)
                  matrix(i, j) -=
                    (sd.phi_u_face[f][q][i] * dt) * sd.face_JxW_moving[f][q];
              }
            }
      }
    };

  } // namespace IncompressibleCHNS
} // namespace Assembly

/* ---------------- Template functions ----------------- */

namespace Assembly
{
  namespace IncompressibleCHNS
  {
    template <int dim,
              typename ScratchData,
              typename CopyData,
              bool with_moving_mesh,
              bool with_enlarged>
    void setup_assemblers(
      const ParameterReader<dim>         &param,
      const ComponentOrdering            &ordering,
      const Table<2, DoFTools::Coupling> &coupling_table,
      std::vector<std::unique_ptr<AssemblerBase<ScratchData, CopyData>>>
        &assemblers)
    {
      // Perform some static checks where possible:
      static_assert(with_moving_mesh == ScratchData::enable_pseudo_solid,
                    "To enable moving_mesh computations in the CHNS "
                    "assemblers, the provided ScratchData should be "
                    "initialized with a pseudo-solid update flag.");
      static_assert(with_enlarged == ScratchData::enable_enlarged,
                    "To enable the enlarged (psi) tracer in the CHNS "
                    "assemblers, the provided ScratchData should be "
                    "initialized with the enlarged update flag.");
      static_assert(!with_enlarged || with_moving_mesh,
                    "The enlarged CHNS solver is ALE only.");

      using namespace BoundaryConditions;

      // There is no traction boundary assembler for the CHNS equations for now
      AssertThrow(!has_boundary_condition(param.fluid_bc, Type::open_mms),
                  ExcMessage(
                    "The open_mms boundary condition is not implemented for "
                    "the Cahn-Hilliard Navier-Stokes solver."));

      const bool supg        = param.stabilization.enable_supg;
      const bool tracer_supg = param.stabilization.enable_tracer_supg;
      constexpr unsigned int moving_mesh_flag =
        with_moving_mesh ? moving_mesh : chns;
      constexpr unsigned int enlarged_flag = with_enlarged ? enlarged : chns;

      // Assign the volume assembler with the flags in @p base_flags (an
      // std::integral_constant), the moving mesh flag and the stabilization
      // flags enabled in the parameters
      const auto add_volume_assembler = [&](auto base_flags) {
        constexpr unsigned int flags =
          decltype(base_flags)::value | moving_mesh_flag | enlarged_flag;

        if (supg && tracer_supg)
          assemblers.emplace_back(
            std::make_unique<
              VolumeAssembler<dim,
                              ScratchData,
                              CopyData,
                              flags | stabilization | tracer_stabilization>>(
              ordering, coupling_table));
        else if (supg)
          assemblers.emplace_back(
            std::make_unique<VolumeAssembler<dim,
                                             ScratchData,
                                             CopyData,
                                             flags | stabilization>>(
              ordering, coupling_table));
        else if (tracer_supg)
          assemblers.emplace_back(
            std::make_unique<VolumeAssembler<dim,
                                             ScratchData,
                                             CopyData,
                                             flags | tracer_stabilization>>(
              ordering, coupling_table));
        else
          assemblers.emplace_back(
            std::make_unique<
              VolumeAssembler<dim, ScratchData, CopyData, flags>>(
              ordering, coupling_table));
      };

      if (param.debug.reference_assemblers)
        add_volume_assembler(std::integral_constant<unsigned int, chns>());
      else
        add_volume_assembler(std::integral_constant<unsigned int, lagrange>());

      if (param.cahn_hilliard.surface_tension_representation ==
          Parameters::CahnHilliard<
            dim>::SurfaceTensionRepresentation::laplace_beltrami)
        assemblers.emplace_back(
          std::make_unique<
            CapillaryBoundaryAssembler<dim, ScratchData, CopyData>>());
    }
  } // namespace IncompressibleCHNS
} // namespace Assembly

#endif
