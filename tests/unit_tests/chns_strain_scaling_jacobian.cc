#include <compare_matrix.h>
#include <incompressible_chns_solver.h>

#include <filesystem>

#include "../tests.h"

#include "chns_jacobian_sweep.h"

// Assembled CHNS Jacobian with the strain scaling of the profile correction,
// against centred differences of the residual. The ratio r is computed from the
// previous time step and frozen: r scales the correction flux and grad(r)
// enters its divergence. A safety factor of 10 makes r vary in space, up to
// about 9, wherever the initial flow stretches the interface.
class StrainScalingJacobianProblem
  : public CHNSJacobianSweepProblem<false, false>
{
public:
  using CHNSJacobianSweepProblem<false, false>::CHNSJacobianSweepProblem;

  double max_ratio = 1.;

  void compare_analytical_matrix_with_fd() override
  {
    CHNSJacobianSweepProblem<false, false>::compare_analytical_matrix_with_fd();
    const auto        &strain = *this->profile_correction_strain;
    const unsigned int n_q    = this->quadrature->size();
    AssertThrow(strain.is_ready(n_q), ExcInternalError());
    for (const auto &cell : this->dof_handler->active_cell_iterators())
      if (cell->is_locally_owned())
        for (unsigned int q = 0; q < n_q; ++q)
          max_ratio =
            std::max(max_ratio, strain.ratio(cell->active_cell_index(), q));
    max_ratio = Utilities::MPI::max(max_ratio, this->mpi_communicator);
  }
};

int main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  deal_II_exceptions::disable_abort_on_exception();
  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    initlog();
  try
  {
    const auto file =
      std::filesystem::path(__FILE__).parent_path().parent_path() /
      "incompressible_chns" / "jacobian_profile_correction.prm";
    for (const bool frozen : {false, true})
    {
      Parameters::BoundaryConditionsData bc;
      read_number_of_boundary_conditions(file.string(), bc);
      ParameterReader<2> param(bc);
      ParameterHandler   prm;
      param.declare(prm);
      prm.parse_input(file.string());
      std::ostringstream extra;
      extra << "subsection Time integration\nset t_end = 0.01\nend\n"
            << "subsection Cahn Hilliard\nsubsection mobility\nset model = "
               "constant\nset constant value = 0.1\nend\n"
            << "subsection profile correction\nset frozen normal = "
            << (frozen ? "true" : "false")
            << "\nsubsection strain scaling\nset enable = true\nset safety "
               "factor = 10\nend\nend\nend\n";
      std::istringstream input(extra.str());
      prm.parse_input(input);
      param.read(prm);
      StrainScalingJacobianProblem problem(param);
      problem.run();
      AssertThrow(problem.comparisons == 2,
                  ExcMessage("Both time states must be checked"));
      AssertThrow(problem.max_ratio > 2.,
                  ExcMessage("The strain ratio must exceed 1 somewhere"));
      if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
        deallog << "Strain-scaled profile correction Jacobian, "
                << (frozen ? "frozen" : "implicit")
                << " normal: 2 time states OK" << std::endl;
    }
  }
  catch (const std::exception &e)
  {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
