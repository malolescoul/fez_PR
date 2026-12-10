
#include <post_processing_handler.h>
#include <postprocessors_and_evaluators.h>

#include <algorithm>
#include <filesystem>
#include <iomanip>
#include <sstream>

template <int dim>
PostProcessingHandler<dim>::PostProcessingHandler(
  const ComponentOrdering                                 &ordering,
  const ParameterReader<dim>                              &param,
  const Triangulation<dim>                                &triangulation,
  const DoFHandler<dim>                                   &dof_handler,
  const std::vector<std::pair<std::string, unsigned int>> &fields_description)
  : ordering(ordering)
  , post_proc_param(param.postprocessing)
  , output_param(param.output)
  , physical_properties(param.physical_properties)
  , fe_param(param.finite_elements)
  , triangulation(&triangulation, typeid(*this).name())
  , dof_handler(&dof_handler, typeid(*this).name())
  , mpi_communicator(dof_handler.get_mpi_communicator())
  , mpi_rank(Utilities::MPI::this_mpi_process(mpi_communicator))
  , cahn_hilliard_param(param.cahn_hilliard)
{
  if (output_param.write_results || output_param.skin.write_results)
  {
    for (const auto &[name, n_comp] : fields_description)
      for (unsigned int d = 0; d < n_comp; ++d)
      {
        solution_names.push_back(name);
        data_component_interpretation.push_back(
          n_comp == 1 ?
            DataComponentInterpretation::component_is_scalar :
            DataComponentInterpretation::component_is_part_of_vector);
      }
  }

  this->attach_triangulation_and_dof_handler(triangulation, dof_handler);

  // Create the required DataPostProcessors
  {
    const auto &pp = param.postprocessing;
    using PP       = Parameters::PostProcessing;

    postprocessors.clear();
    const bool geometric =
      param.cahn_hilliard.surface_tension_representation ==
      Parameters::CahnHilliard<
        dim>::SurfaceTensionRepresentation::laplace_beltrami;
    if (pp.surface_tension_force.enable && !geometric)
      postprocessors.emplace_back(
        std::make_unique<
          PostProcessingTools::SurfaceTensionForcePostProcessor<dim>>(
          ordering));
    if (!geometric &&
        ordering.has_variable(SolverInfo::VariableType::phase_tracer) &&
        ordering.has_variable(SolverInfo::VariableType::phase_potential) &&
        ordering.has_variable(SolverInfo::VariableType::pressure))
      postprocessors.emplace_back(
        std::make_unique<PostProcessingTools::AbelsPressurePostProcessor<dim>>(
          ordering));
    if (pp.density.enable &&
        pp.density.method == PP::Density::ComputationMethod::discontinuous)
      postprocessors.emplace_back(
        std::make_unique<PostProcessingTools::DensityPostProcessor<dim>>(
          ordering, param));
    if (pp.vorticity.enable and
        pp.vorticity.method == PP::Vorticity::ComputationMethod::discontinuous)
      postprocessors.emplace_back(
        std::make_unique<PostProcessingTools::VorticityPostProcessor<dim>>(
          ordering));
    if (pp.q_criterion.enable and
        pp.q_criterion.method ==
          PP::QCriterion::ComputationMethod::discontinuous)
      postprocessors.emplace_back(
        std::make_unique<PostProcessingTools::QCriterionPostProcessor<dim>>(
          ordering));
  }
}

template <int dim>
void PostProcessingHandler<dim>::attach_triangulation_and_dof_handler(
  const Triangulation<dim> &triangulation,
  const DoFHandler<dim>    &dof_handler)
{
  Assert(&dof_handler.get_triangulation() == &triangulation,
         ExcMessage("The provided triangulation does not match the one "
                    "attached to the provided DoFHandler"));

  geometric_force.reset();
  // Assign triangulation and dof handler to this object
  this->triangulation = &triangulation;
  this->dof_handler   = &dof_handler;

  // Create new DataOuts
  if (output_param.write_results)
  {
    data_out = std::make_unique<DataOut<dim>>();
    data_out->attach_dof_handler(dof_handler);

    // Write high-order elements if needed
    if (fe_param.mapping_degree > 1)
    {
      DataOutBase::VtkFlags flags;
      flags.write_higher_order_cells = true;
      data_out->set_flags(flags);
    }
  }

  if (output_param.skin.write_results)
  {
    // build_patches is not (yet) implemented for DataOutFaces in hp context,
    // but at this point the dof_handler might not yet be initialized.
    // The check is done in output_skin_fields instead.
    data_out_skin =
      std::make_unique<PostProcessingTools::DataOutFacesOnBoundary<dim>>(
        triangulation, output_param.skin.boundary_id);
    data_out_skin->attach_dof_handler(dof_handler);

    // Write high-order elements if needed
    if (fe_param.mapping_degree > 1)
    {
      DataOutBase::VtkFlags flags;
      flags.write_higher_order_cells = true;
      data_out_skin->set_flags(flags);
    }
  }

  // Clear the stored cell-based vectors
  subdomains.reinit(0);
  slice_indices.reinit(0);
}

template <int dim>
void PostProcessingHandler<dim>::add_pvd_record(
  const std::string                           &pvtu_file,
  const TimeHandler                           &time_handler,
  const PrefixData                            &prefix_data,
  std::vector<std::pair<double, std::string>> &records,
  std::vector<std::pair<double, std::string>> &prerefinement_records) const
{
  if (prefix_data.is_prerefinement_step)
  {
    prerefinement_records.emplace_back(
      static_cast<double>(prefix_data.prerefinement_step), pvtu_file);
    return;
  }

  /**
   * When using more than one time subinterval, we currently output at the end
   * of an interval the solution on both the previous and current interval, to
   * assess the quality of the solution transfer between meshes. These
   * solutions are associated with the same time, and ParaView does not seem
   * to show both solutions if the "timestep" in the same in the .pvd file.
   * The "part" keyword does not seem to help either.
   *
   * Instead, the timestep at the beginning of an interval is set to t +
   * epsilon.
   */
  double current_time = time_handler.current_time;
  if (output_param.fixed_point.show_solution_transfer)
    if (prefix_data.is_time_subinterval && prefix_data.interval_index > 0 &&
        time_handler.current_time_iteration_in_interval == 0)
    {
      const double eps = 1e-12;
      // Make sure the time step is greater than this epsilon, just in case
      Assert(time_handler.get_current_timestep() > eps, ExcInternalError());
      current_time += eps;
    }

  /**
   * If steady, use time step counter as pseudo-time,
   * otherwise use current time.
   */
  records.emplace_back(time_handler.is_steady() ?
                         static_cast<double>(
                           time_handler.current_time_iteration) :
                         current_time,
                       pvtu_file);
}

template <int dim>
void PostProcessingHandler<dim>::write_pvd(const PrefixData &prefix_data) const
{
  if (mpi_rank != 0)
    return;

  std::string suffix = "";
  prefix_data.append_to_prefix_or_suffix(output_param, true, suffix);
  suffix += ".pvd";

  const auto write_record =
    [&](const std::string                                 &prefix,
        const std::vector<std::pair<double, std::string>> &records) {
      const std::string file_name = output_param.output_dir + prefix + suffix;
      std::ofstream     pvd_output(file_name);
      AssertThrow(pvd_output, ExcFileNotOpen(file_name));
      DataOutBase::write_pvd_record(pvd_output, records);
    };

  if (prefix_data.is_prerefinement_step)
  {
    if (!prerefinements_pseudotimes_and_names.empty())
      write_record(output_param.output_prefix,
                   prerefinements_pseudotimes_and_names);
    if (!prerefinements_pseudotimes_and_names_skin.empty())
      write_record(output_param.skin.output_prefix,
                   prerefinements_pseudotimes_and_names_skin);
  }
  else
  {
    if (output_param.write_results)
      write_record(output_param.output_prefix, visualization_times_and_names);
    if (output_param.skin.write_results)
      write_record(output_param.skin.output_prefix,
                   visualization_times_and_names_skin);
  }
}

template <int dim>
void PostProcessingHandler<dim>::create_slices()
{
  const std::string &dir = post_proc_param.slices.along_which_axis;

  AssertThrow(dir == "x" || dir == "y" || (dim == 3 && dir == "z"),
              ExcMessage(dim == 2 ?
                           "slicing_direction must be 'x' or 'y' in 2D." :
                           "slicing_direction must be 'x', 'y' or 'z' in 3D."));

  using SliceAxis      = PostProcessingTools::SliceAxis;
  const SliceAxis axis = (dir == "x" ? SliceAxis::x :
                          dir == "y" ? SliceAxis::y :
                                       SliceAxis::z);

  for (const auto id : post_proc_param.slices.boundary_ids)
    PostProcessingTools::set_slice_index_on_boundary<dim>(
      *triangulation, id, post_proc_param.slices.n_slices, axis);

  // Store slice indices as cell-based data.
  // If a face is on the sliced boundary, set its cell slice index to the
  // face user index.
  slice_indices.reinit(triangulation->n_active_cells());
  for (const auto &cell : triangulation->active_cell_iterators())
    if (cell->is_locally_owned())
      for (const auto &face : cell->face_iterators())
        if (face->at_boundary() &&
            std::binary_search(post_proc_param.slices.boundary_ids.begin(),
                               post_proc_param.slices.boundary_ids.end(),
                               face->boundary_id()))
        {
          slice_indices[cell->active_cell_index()] = face->user_index();
          break;
        }
}

template <int dim>
void PostProcessingHandler<dim>::clear()
{
  if (data_out)
    data_out->clear_data_vectors();
  if (data_out_skin)
    data_out_skin->clear_data_vectors();
  visualization_times_and_names.clear();
  visualization_times_and_names_skin.clear();
  geometric_force.reset();
  surface_tension_force_table.clear();
  surface_tension_force_last_iteration = numbers::invalid_unsigned_int;
  subdomains.reinit(0);
  slice_indices.reinit(0);
}

template <int dim>
void PostProcessingHandler<dim>::write_table_if_needed(
  const std::string                                    &key,
  const std::string                                    &file_prefix,
  const Parameters::PostProcessing::PostProcessingFile &postproc_param,
  const TimeHandler                                    &time_handler) const
{
  if (mpi_rank == 0 &&
      should_output_postprocessing(time_handler, postproc_param))
  {
    const std::string file_name = table_file_name(file_prefix);
    std::ofstream     outfile(file_name);
    AssertThrow(outfile, ExcFileNotOpen(file_name));
    write_table(key, outfile);
  }
}

template <int dim>
void PostProcessingHandler<dim>::write_table(const std::string &key,
                                             std::ostream      &out) const
{
  if (mpi_rank != 0)
    return;

  // TableHandler formats each entry with the precision and notation of its
  // column, so the flags of the stream do not apply.
  const auto it = tables.find(key);
  if (it != tables.end())
    it->second.write_text(out);
}

template <int dim>
void PostProcessingHandler<dim>::write_table(
  std::ostream                                         &out,
  const TableHandler                                   &table,
  const Parameters::PostProcessing::PostProcessingFile &postproc_file) const
{
  if (mpi_rank == 0)
  {
    out << std::scientific << std::setprecision(postproc_file.precision);
    table.write_text(out);
  }
}

template <int dim>
void PostProcessingHandler<dim>::process_surface_tension_force(
  const Tensor<1, dim> &force,
  const double          integral_magnitude,
  const TimeHandler    &time)
{
  const auto &param = post_proc_param.surface_tension_force;
  std::string error;
  if (mpi_rank == 0 &&
      surface_tension_force_last_iteration != time.current_time_iteration)
    try
    {
      auto      &table = surface_tension_force_table;
      const auto add   = [&](const std::string &name, const double value) {
        table.add_value(name, value);
        table.set_precision(name, param.precision);
        table.set_scientific(name, true);
      };
      add("time", time.current_time);
      table.add_value("iteration", time.current_time_iteration);
      const std::array<std::string, 3> names{{"Fx", "Fy", "Fz"}};
      for (unsigned int d = 0; d < dim; ++d)
        add(names[d], force[d]);
      add("resultant_norm", force.norm());
      add("integral_magnitude", integral_magnitude);
      if (param.verbosity == Parameters::Verbosity::verbose)
        std::cout << "Surface tension force at t=" << time.current_time << ": "
                  << force << std::endl;
      if (should_output_postprocessing(time, param))
      {
        std::filesystem::create_directories(output_param.output_dir);
        const auto    filename = table_file_name(param.output_prefix);
        std::ofstream out(filename);
        AssertThrow(out.good(), ExcMessage("Cannot write " + filename));
        write_table(out, table, param);
        AssertThrow(out.good(), ExcMessage("Failed to write " + filename));
      }
      surface_tension_force_last_iteration = time.current_time_iteration;
    }
    catch (const std::exception &exception)
    {
      error = exception.what();
    }
  error = Utilities::MPI::broadcast(mpi_communicator, error, 0);
  AssertThrow(error.empty(), ExcMessage(error));
}

template <int dim>
std::unique_ptr<PostProcessingTools::PostprocessorAtDofBase<dim>>
PostProcessingHandler<dim>::create_field_postprocessor(
  const PostProcessingTools::PostprocessorAtDofTypes type,
  const ParameterReader<dim>                        &param,
  const Mapping<dim>                                &mapping,
  const Quadrature<dim>                             &cell_quadrature,
  const bool                                         with_moving_mesh)
{
  using namespace PostProcessingTools;
  using Vorticity  = Parameters::PostProcessing::Vorticity;
  using QCriterion = Parameters::PostProcessing::QCriterion;
  using Field      = Parameters::PostProcessing::PostProcessingField;

  switch (type)
  {
    case PostprocessorAtDofTypes::vorticity:
      switch (param.postprocessing.vorticity.method)
      {
        case Vorticity::ComputationMethod::discontinuous:
          // Nothing to do: the DataPostprocessor was created in the
          // constructor.
          return nullptr;
        case Vorticity::ComputationMethod::l2_projection:
          return std::make_unique<
            FieldPostprocessorGenerator<dim, VorticityEvaluator, L2Projection>>(
            param,
            ordering,
            mapping,
            *dof_handler,
            cell_quadrature,
            with_moving_mesh);
        case Vorticity::ComputationMethod::weighted_average:
          return std::make_unique<
            FieldPostprocessorGenerator<dim,
                                        VorticityEvaluator,
                                        WeightedAverage>>(param,
                                                          ordering,
                                                          mapping,
                                                          *dof_handler,
                                                          cell_quadrature,
                                                          with_moving_mesh);
        default:
          DEAL_II_NOT_IMPLEMENTED();
      }
    case PostprocessorAtDofTypes::q_criterion:
      switch (param.postprocessing.q_criterion.method)
      {
        case QCriterion::ComputationMethod::discontinuous:
          // Nothing to do: the DataPostprocessor was created in the
          // constructor.
          return nullptr;
        case QCriterion::ComputationMethod::l2_projection:
          return std::make_unique<
            FieldPostprocessorGenerator<dim,
                                        QCriterionEvaluator,
                                        L2Projection>>(param,
                                                       ordering,
                                                       mapping,
                                                       *dof_handler,
                                                       cell_quadrature,
                                                       with_moving_mesh);
        case QCriterion::ComputationMethod::weighted_average:
          return std::make_unique<
            FieldPostprocessorGenerator<dim,
                                        QCriterionEvaluator,
                                        WeightedAverage>>(param,
                                                          ordering,
                                                          mapping,
                                                          *dof_handler,
                                                          cell_quadrature,
                                                          with_moving_mesh);
        default:
          DEAL_II_NOT_IMPLEMENTED();
      }
    case PostprocessorAtDofTypes::mesh_velocity:
      return std::make_unique<MeshVelocityPostprocessor<dim>>(
        ordering, param, mapping, *dof_handler, cell_quadrature);
    case PostprocessorAtDofTypes::density:
      switch (param.postprocessing.density.method)
      {
        case Field::ComputationMethod::l2_projection:
          return std::make_unique<
            FieldPostprocessorGenerator<dim, DensityEvaluator, L2Projection>>(
            param,
            ordering,
            mapping,
            *dof_handler,
            cell_quadrature,
            with_moving_mesh);
        case Field::ComputationMethod::weighted_average:
          return std::make_unique<FieldPostprocessorGenerator<dim,
                                                              DensityEvaluator,
                                                              WeightedAverage>>(
            param,
            ordering,
            mapping,
            *dof_handler,
            cell_quadrature,
            with_moving_mesh);
        case Field::ComputationMethod::discontinuous:
          // Direct visualization is handled by the DataPostprocessor created
          // in the constructor; no projected field is needed.
          return nullptr;
      }
      DEAL_II_ASSERT_UNREACHABLE();
      return nullptr;
    case PostprocessorAtDofTypes::mobility:
      switch (param.postprocessing.mobility.method)
      {
        case Field::ComputationMethod::l2_projection:
          return std::make_unique<
            FieldPostprocessorGenerator<dim, MobilityEvaluator, L2Projection>>(
            param,
            ordering,
            mapping,
            *dof_handler,
            cell_quadrature,
            with_moving_mesh);
        case Field::ComputationMethod::weighted_average:
          return std::make_unique<FieldPostprocessorGenerator<dim,
                                                              MobilityEvaluator,
                                                              WeightedAverage>>(
            param,
            ordering,
            mapping,
            *dof_handler,
            cell_quadrature,
            with_moving_mesh);
        case Field::ComputationMethod::discontinuous:
          AssertThrow(false,
                      ExcMessage("Mobility postprocessing supports 'l2 "
                                 "projection' and 'weighted average'."));
          return nullptr;
      }
      DEAL_II_ASSERT_UNREACHABLE();
      return nullptr;
    default:
      DEAL_II_NOT_IMPLEMENTED();
  }
  DEAL_II_ASSERT_UNREACHABLE();
  return nullptr;
}

template <int dim>
void PostProcessingHandler<dim>::create_field_postprocessors(
  const ParameterReader<dim> &param,
  const Mapping<dim>         &mapping,
  const Quadrature<dim>      &cell_quadrature,
  const bool                  with_moving_mesh)
{
  for (const auto &[type, postprocessor_param_ptr] :
       param.postprocessing.field_postprocessors)
    if (postprocessor_param_ptr->enable)
      field_postprocessors[type] = create_field_postprocessor(
        type, param, mapping, cell_quadrature, with_moving_mesh);
}

template <int dim>
void PostProcessingHandler<dim>::process_chns_energy(
  const CHNSEnergy::Integrals &data,
  const TimeHandler           &time)
{
  using I       = CHNSEnergy::Integrals;
  const auto &v = data.values;
  if (chns_energy_last_iteration == time.current_time_iteration)
    return;
  const bool first = !chns_energy_initialized;
  const bool power_available =
    time.is_steady() ||
    (time.current_time_iteration > 0 &&
     time.current_time_iteration != time.time_iteration_at_last_restart);
  const auto power = [&](double value) {
    return power_available ? value : std::numeric_limits<double>::quiet_NaN();
  };
  if (first)
  {
    chns_energy_initialized    = true;
    chns_energy_reference_time = chns_energy_last_time = time.current_time;
    chns_initial_mass                                  = v[I::AffineMass];
    chns_initial_phase                                 = v[I::Phase];
    chns_initial_energy = chns_previous_energy = data.total_energy();
  }
  const double dt = time.current_time - chns_energy_last_time;
  for (unsigned int k = 0; k < 3; ++k)
    chns_stabilization_work[k] += dt * v[I::SUPGPower + k];
  chns_energy_last_time      = time.current_time;
  chns_energy_last_iteration = time.current_time_iteration;
  const std::array<const Parameters::PostProcessing::PostProcessingFile *, 4>
              parameters{{&post_proc_param.chns_conservation,
                          &post_proc_param.chns_energy,
                          &post_proc_param.chns_phase_energy,
                          &post_proc_param.chns_stabilization_energy}};
  std::string error;
  if (mpi_rank == 0)
    try
    {
      for (unsigned int k = 0; k < parameters.size(); ++k)
      {
        const auto &param = *parameters[k];
        if (!param.enable)
          continue;
        auto      &table = chns_energy_tables[k];
        const auto add   = [&](const std::string &name, double value) {
          table.add_value(name, value);
          table.set_precision(name, param.precision);
          table.set_scientific(name, true);
        };
        add("time", time.current_time);
        add("reference_time", chns_energy_reference_time);
        table.add_value("iteration", time.current_time_iteration);
        if (k == 0)
        {
          add("domain_volume", v[I::Volume]);
          add("phase_integral", v[I::Phase]);
          add("mass_affine", v[I::AffineMass]);
          add("mass_positive", v[I::PositiveMass]);
          add("phase_change_from_reference", v[I::Phase] - chns_initial_phase);
          add("mass_change_from_reference",
              v[I::AffineMass] - chns_initial_mass);
          add("divergence_l2", std::sqrt(v[I::DivergenceSquared]));
          add("phase_overshoot_volume", v[I::PhaseOvershootVolume]);
          add("density_extension_l1", v[I::DensityExtensionL1]);
          add("phase_divergence", v[I::PhaseDivergence]);
        }
        if (k == 1 || k == 2)
        {
          const std::array<std::string, 4> names{{"kinetic_energy",
                                                  "bulk_energy",
                                                  "gradient_energy",
                                                  "gravitational_energy"}};
          const unsigned int               count = k == 1 ? 1 : 2;
          for (unsigned int phase = 0; phase < count; ++phase)
          {
            const unsigned int offset =
              k == 1 ? static_cast<unsigned int>(I::Kinetic) :
                       I::Phase0Kinetic + 4 * phase;
            const std::string suffix =
              k == 1 ? "" : "_phase_" + std::to_string(phase);
            double total = 0.;
            for (unsigned int e = 0; e < 4; ++e)
            {
              add(names[e] + suffix, v[offset + e]);
              total += v[offset + e];
            }
            add("total_energy" + suffix, total);
          }
        }
        if (k == 1)
        {
          add("energy_change_from_reference",
              data.total_energy() - chns_initial_energy);
          add("energy_step_change", data.total_energy() - chns_previous_energy);
          add("viscous_dissipation", v[I::Viscous]);
          add("diffusive_dissipation", v[I::Diffusive]);
          add("profile_correction_power", v[I::CorrectionPower]);
          add("body_force_power", v[I::BodyPower]);
          add("source_power", power(v[I::SourcePower]));
          add("temporal_power", power(v[I::TemporalPower]));
          add("transport_power", power(v[I::TransportPower]));
          add("stabilization_power", power(data.stabilization_power()));
          // Volume identity for kinetic + free energy, before adding boundary
          // work. The gravitational energy is reported separately above.
          const double residual = v[I::TemporalPower] + v[I::TransportPower] +
                                  v[I::Viscous] + v[I::Diffusive] +
                                  v[I::CorrectionPower] + v[I::SourcePower] -
                                  v[I::BodyPower] + data.stabilization_power();
          add("volume_free_kinetic_power_residual", power(residual));
        }
        if (k == 3)
        {
          const std::array<std::string, 3> names{
            {"momentum_supg", "pspg", "tracer_supg"}};
          for (unsigned int j = 0; j < 3; ++j)
          {
            add(names[j] + "_power", power(v[I::SUPGPower + j]));
            add(names[j] + "_work", chns_stabilization_work[j]);
          }
          add("total_power", power(data.stabilization_power()));
          add("total_work",
              chns_stabilization_work[0] + chns_stabilization_work[1] +
                chns_stabilization_work[2]);
        }
        if (param.verbosity == Parameters::Verbosity::verbose)
          std::cout << param.output_prefix << " at t=" << time.current_time
                    << ": energy=" << data.total_energy()
                    << ", stabilization power=" << data.stabilization_power()
                    << std::endl;
        if (should_output_postprocessing(time, param))
        {
          std::filesystem::create_directories(output_param.output_dir);
          const auto    filename = table_file_name(param.output_prefix);
          std::ofstream out(filename);
          AssertThrow(out.good(), ExcMessage("Cannot write " + filename));
          write_table(out, table, param);
          AssertThrow(out.good(), ExcMessage("Failed to write " + filename));
        }
      }
    }
    catch (const std::exception &exception)
    {
      error = exception.what();
    }
  error = Utilities::MPI::broadcast(mpi_communicator, error, 0);
  AssertThrow(error.empty(), ExcMessage(error));
  chns_previous_energy = data.total_energy();
}

template class PostProcessingHandler<2>;
template class PostProcessingHandler<3>;
