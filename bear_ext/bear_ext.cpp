// chatak's BeAR extension (chatak._bear_ext): BeAR's transmission model with numpy arrays in and out, and the grey
// cloud deck and the haze computed in place (on the GPU with a CUDA build), instead of a cloud optical-depth array
// passed through BeAR's Python module (which pybind11 converts element by element).
//
// It is compiled against an unmodified BeAR (its headers and the static libraries of its Python build) and uses
// BeAR's TransmissionModel through a subclass: the atmosphere, the gas opacities, and the transit depth are BeAR's;
// only the cloud optical depths are set here. BeAR's own calcSpectrum does the same with a FixedCloudModel built from
// the array (see src/forward_model/transmission/transmission.cpp), so the spectra are the same.
//
// SPDX-License-Identifier: GPL-3.0-or-later
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "config/global_config.h"
#include "spectral_grid/spectral_grid.h"
#include "observations/observations.h"
#include "forward_model/transmission/transmission.h"
#include "CUDA_kernels/data_management_kernels.h"

#include "cloud_kernels.h"

#ifndef CHATAK_BEAR_COMMIT
#define CHATAK_BEAR_COMMIT "unknown"
#endif

namespace py = pybind11;

namespace chatak_ext {


class ChatakTransmissionModel : public bear::TransmissionModel {
  public:
    ChatakTransmissionModel(
      bear::GlobalConfig* config_,
      bear::SpectralGrid* spectral_grid_,
      const size_t nb_grid_points_,
      const std::vector<std::string>& opacity_species_symbol,
      const std::vector<std::string>& opacity_species_folder)
      : bear::TransmissionModel(
          config_, spectral_grid_, nb_grid_points_, opacity_species_symbol, opacity_species_folder)
    {}

    ~ChatakTransmissionModel()
    {
      deviceFree(grey_dev);
      deviceFree(haze_coeff_dev);
      deviceFree(cross_sections_dev);
    }

    size_t nbSpectralPoints() const { return spectral_grid->nbSpectralPoints(); }
    size_t nbGridPoints() const { return nb_grid_points; }
    size_t nbHaze() const { return nb_haze; }

    // Cross sections of the haze species [nb_haze x nb_spectral, wavenumber order], set once
    void setHazeCrossSections(const std::vector<double>& cross_sections, const size_t nb_species)
    {
      const size_t nb_spectral = nbSpectralPoints();

      if (cross_sections.size() != nb_species * nb_spectral)
        throw std::invalid_argument("the haze cross sections must have nb_species x nb_spectral_points values");

      cross_sections_host = cross_sections;
      nb_haze = nb_species;

      if (config->use_gpu)
      {
        deviceFree(cross_sections_dev);
        deviceFree(haze_coeff_dev);

        if (nb_haze > 0)
        {
          std::vector<float> values(cross_sections.begin(), cross_sections.end());
          cross_sections_dev = deviceAlloc(values.size());
          copyToDevice(cross_sections_dev, values.data(), values.size());
          haze_coeff_dev = deviceAlloc((nb_grid_points - 1) * nb_haze);
        }
      }
    }

    // Transit depth [ppm, wavenumber order], as bear.TransmissionModel.calcSpectrum, with the layer cloud optical
    // depths tau[l][w] = grey[l] + sum_s haze_coeff[l][s] * cross_sections[s][w] (layers from the bottom up; grey
    // and haze_coeff may be empty, i.e., no term)
    std::vector<double> spectrum(
      const double surface_gravity,
      const double planet_radius,
      const double radius_ratio,
      const std::vector<double>& pressure,
      const std::vector<double>& temperature,
      const std::vector<std::string>& species_symbol,
      const std::vector<std::vector<double>>& mixing_ratios,
      const std::vector<double>& grey,
      const std::vector<double>& haze_coeff,
      const bool use_variable_gravity,
      const double reference_pressure)
    {
      const size_t nb_spectral = nbSpectralPoints();
      const size_t nb_layers = nb_grid_points - 1;

      if (pressure.size() != nb_grid_points || temperature.size() != nb_grid_points)
        throw std::invalid_argument("pressure and temperature must have nb_grid_points values");
      if (!grey.empty() && grey.size() != nb_layers)
        throw std::invalid_argument("grey must have nb_grid_points - 1 values");
      if (!haze_coeff.empty() && (nb_haze == 0 || haze_coeff.size() != nb_layers * nb_haze))
        throw std::invalid_argument("haze_coeff must have (nb_grid_points - 1) x nb_haze values (set the haze cross "
                                    "sections first)");

      atmosphere.reference_pressure = reference_pressure;

      atmosphere.setAtmosphericStructure(
        surface_gravity,
        planet_radius,
        use_variable_gravity,
        pressure,
        temperature,
        species_symbol,
        mixing_ratios);

      const double bottom_radius = atmosphere.bottom_radius;
      const double star_radius = planet_radius / radius_ratio;
      const bool use_clouds = !grey.empty() || !haze_coeff.empty();

      cloud_models.clear();
      std::vector<double> spectrum(nb_spectral, 0.0);

      if (config->use_gpu)
      {
        opacity_calc.calculateGPU(cloud_models, std::vector<double> {});

        float* cloud_optical_depth_dev = nullptr;

        if (use_clouds)
        {
          if (!grey.empty())
          {
            if (grey_dev == nullptr)
              grey_dev = deviceAlloc(nb_layers);

            std::vector<float> values(grey.begin(), grey.end());
            copyToDevice(grey_dev, values.data(), values.size());
          }

          if (!haze_coeff.empty())
          {
            std::vector<float> values(haze_coeff.begin(), haze_coeff.end());
            copyToDevice(haze_coeff_dev, values.data(), values.size());
          }

          //BeAR's buffer of the cloud layer optical depths (allocated by OpacityCalculation for transmission models)
          cloud_optical_depth_dev = opacity_calc.cloud_optical_depths_dev;

          if (cloud_optical_depth_dev == nullptr)
            throw std::runtime_error("BeAR has no cloud optical-depth buffer on the GPU");

          cloudOpticalDepthGPU(
            cloud_optical_depth_dev,
            grey.empty() ? nullptr : grey_dev,
            haze_coeff.empty() ? nullptr : haze_coeff_dev,
            cross_sections_dev,
            nb_layers,
            nb_spectral,
            haze_coeff.empty() ? 0 : nb_haze);
        }

        if (model_spectrum_gpu_ == nullptr)
          bear::allocateOnDevice(model_spectrum_gpu_, nb_spectral);

        calcTransitDepthGPU(
          model_spectrum_gpu_,
          opacity_calc.absorption_coeff_gpu,
          opacity_calc.scattering_coeff_dev,
          cloud_optical_depth_dev,
          atmosphere,
          nb_spectral,
          bottom_radius,
          star_radius);

        std::vector<float> spectrum_float(nb_spectral);
        bear::moveToHost(model_spectrum_gpu_, spectrum_float);
        spectrum.assign(spectrum_float.begin(), spectrum_float.end());
      }
      else
      {
        opacity_calc.calculate(cloud_models, std::vector<double> {});

        //extinction coefficient of level j: optical depth of the layer below it divided by its thickness, as
        //CloudModel::convertOpticalDepth
        cloud_extinction.assign(nb_spectral, std::vector<double>(nb_grid_points, 0.0));

        if (use_clouds)
        {
          for (size_t j = 1; j < nb_grid_points; ++j)
          {
            const size_t l = j - 1;
            const double delta_z = atmosphere.altitude[j] - atmosphere.altitude[j-1];

            for (size_t w = 0; w < nb_spectral; ++w)
            {
              double tau = grey.empty() ? 0.0 : grey[l];

              if (!haze_coeff.empty())
                for (size_t s = 0; s < nb_haze; ++s)
                  tau += haze_coeff[l * nb_haze + s] * cross_sections_host[s * nb_spectral + w];

              cloud_extinction[w][j] = tau / delta_z;
            }
          }
        }

        calcTransmissionSpectrum(bottom_radius, star_radius, spectrum);
      }

      return spectrum;
    }

  private:
    size_t nb_haze = 0;
    std::vector<double> cross_sections_host;
    float* cross_sections_dev = nullptr;
    float* haze_coeff_dev = nullptr;
    float* grey_dev = nullptr;
};



// BeAR's configuration, spectral grid, and transmission model of one or several wavelength ranges (e.g., the instruments
// that share a spectrum). Members are destroyed in reverse order: the model before the grid and the configuration it
// points to.
class TransmissionEngine {
  public:
    TransmissionEngine(
      const bool use_gpu,
      const double resolution,
      const std::vector<std::vector<double>>& wavelength_ranges,
      const size_t nb_grid_points,
      const std::vector<std::string>& opacity_species_symbol,
      const std::vector<std::string>& opacity_species_folder,
      const unsigned int nb_omp_processes)
    {
      if (use_gpu && !hasCuda())
        throw std::runtime_error("chatak's BeAR extension was built without CUDA: use_gpu must be false.");
      if (nb_grid_points < 2)
        throw std::invalid_argument("nb_grid_points must be at least 2");

      config = std::make_unique<bear::GlobalConfig>();
      config->use_gpu = use_gpu;
      config->forward_model_type = "transmission";
      config->cross_section_file_path = "";
      config->wavenumber_file_path = "";
      config->spectral_disecretisation = 2;          //constant resolving power
      config->spectral_resolution = resolution;
      config->nb_omp_processes = nb_omp_processes;

      if (wavelength_ranges.empty())
        throw std::invalid_argument("wavelength_ranges must contain at least one (min, max) range");

      //one spectral grid for all ranges, built as in BeAR's retrievals (SpectralGrid::sampleSpectralGrid): overlapping
      //ranges are joined and the gaps between ranges are left out. The observations only carry their wavelength range
      //(BeAR's order: longest wavelength first); they have no bands and are discarded after the grid is built.
      grid = std::make_unique<bear::SpectralGrid>(config.get());
      {
        std::vector<bear::Observation> observations;
        observations.reserve(wavelength_ranges.size());

        for (const auto& range : wavelength_ranges)
        {
          if (range.size() != 2 || !(range[0] > 0) || !(range[1] > range[0]))
            throw std::invalid_argument("each wavelength range must be (min, max) with 0 < min < max [micron]");

          observations.emplace_back(config.get(), grid.get());
          observations.back().wavelength_edges = {range[1], range[0]};
        }

        grid->sampleSpectralGrid(observations);
      }
      model = std::make_unique<ChatakTransmissionModel>(
        config.get(), grid.get(), nb_grid_points, opacity_species_symbol, opacity_species_folder);
    }

    py::array_t<double> wavelengths() const
    {
      const std::vector<double>& values = grid->wavelength_list;
      py::array_t<double> out(values.size());
      std::copy(values.begin(), values.end(), out.mutable_data());
      return out;
    }

    void setHazeCrossSections(py::array_t<double, py::array::c_style | py::array::forcecast> cross_sections)
    {
      if (cross_sections.ndim() != 2 || static_cast<size_t>(cross_sections.shape(1)) != model->nbSpectralPoints())
        throw std::invalid_argument("cross_sections must be an array of shape (nb_species, nb_spectral_points)");

      std::vector<double> values(cross_sections.data(), cross_sections.data() + cross_sections.size());
      model->setHazeCrossSections(values, cross_sections.shape(0));
    }

    py::array_t<double> spectrum(
      const double surface_gravity,
      const double planet_radius,
      const double radius_ratio,
      py::array_t<double, py::array::c_style | py::array::forcecast> pressure,
      py::array_t<double, py::array::c_style | py::array::forcecast> temperature,
      const std::vector<std::string>& species_symbol,
      py::array_t<double, py::array::c_style | py::array::forcecast> mixing_ratios,
      py::object grey,
      py::object haze_coeff,
      const bool use_variable_gravity,
      const double reference_pressure)
    {
      const size_t nb_levels = model->nbGridPoints();

      std::vector<double> p(pressure.data(), pressure.data() + pressure.size());
      std::vector<double> t(temperature.data(), temperature.data() + temperature.size());

      if (mixing_ratios.ndim() != 2 || static_cast<size_t>(mixing_ratios.shape(0)) != nb_levels
          || static_cast<size_t>(mixing_ratios.shape(1)) != species_symbol.size())
        throw std::invalid_argument("mixing_ratios must be an array of shape (nb_grid_points, nb_species)");

      const size_t nb_species = species_symbol.size();
      std::vector<std::vector<double>> mixing(nb_levels, std::vector<double>(nb_species));

      for (size_t i = 0; i < nb_levels; ++i)
        std::copy(mixing_ratios.data() + i * nb_species, mixing_ratios.data() + (i + 1) * nb_species, mixing[i].begin());

      std::vector<double> grey_values, haze_values;

      if (!grey.is_none())
      {
        auto a = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(grey);
        if (!a) throw std::invalid_argument("grey must be an array or None");
        grey_values.assign(a.data(), a.data() + a.size());
      }

      if (!haze_coeff.is_none())
      {
        auto a = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(haze_coeff);
        if (!a) throw std::invalid_argument("haze_coeff must be an array or None");
        haze_values.assign(a.data(), a.data() + a.size());
      }

      std::vector<double> values;
      {
        py::gil_scoped_release release;
        values = model->spectrum(
          surface_gravity, planet_radius, radius_ratio, p, t, species_symbol, mixing, grey_values, haze_values,
          use_variable_gravity, reference_pressure);
      }

      py::array_t<double> out(values.size());
      std::copy(values.begin(), values.end(), out.mutable_data());
      return out;
    }

    size_t nbSpectralPoints() const { return model->nbSpectralPoints(); }
    size_t nbGridPoints() const { return model->nbGridPoints(); }
    bool useGpu() const { return config->use_gpu; }

  private:
    std::unique_ptr<bear::GlobalConfig> config;
    std::unique_ptr<bear::SpectralGrid> grid;
    std::unique_ptr<ChatakTransmissionModel> model;
};

}



PYBIND11_MODULE(_bear_ext, m) {
  m.doc() = "chatak's BeAR extension: BeAR's transmission model with numpy arrays and clouds computed in place.";
  m.attr("version") = 2;
  m.attr("bear_commit") = CHATAK_BEAR_COMMIT;
  m.attr("cuda") = chatak_ext::hasCuda();

  py::class_<chatak_ext::TransmissionEngine>(m, "TransmissionEngine")
    .def(py::init<bool, double, const std::vector<std::vector<double>>&, size_t, const std::vector<std::string>&,
                  const std::vector<std::string>&, unsigned int>(),
         py::arg("use_gpu"), py::arg("resolution"), py::arg("wavelength_ranges"),
         py::arg("nb_grid_points"), py::arg("opacity_species_symbol"), py::arg("opacity_species_folder"),
         py::arg("nb_omp_processes") = 1)
    .def("wavelengths", &chatak_ext::TransmissionEngine::wavelengths,
         "BeAR's wavelengths [micron] (BeAR's order: wavenumbers ascending)")
    .def("set_haze_cross_sections", &chatak_ext::TransmissionEngine::setHazeCrossSections, py::arg("cross_sections"),
         "Cross sections [cm^2] of the haze species, shape (nb_species, nb_spectral_points), wavenumber order")
    .def("spectrum", &chatak_ext::TransmissionEngine::spectrum,
         py::arg("surface_gravity"), py::arg("planet_radius"), py::arg("radius_ratio"), py::arg("pressure"),
         py::arg("temperature"), py::arg("species_symbol"), py::arg("mixing_ratios"), py::arg("grey") = py::none(),
         py::arg("haze_coeff") = py::none(), py::arg("use_variable_gravity") = true,
         py::arg("reference_pressure") = 0.0,
         "Transit depth [ppm, wavenumber order], as bear.TransmissionModel.calcSpectrum. Clouds: layer optical depths "
         "tau[l, w] = grey[l] + sum_s haze_coeff[l, s] * cross_sections[s, w] (layers bottom up); grey and haze_coeff "
         "may be None.")
    .def_property_readonly("nb_spectral_points", &chatak_ext::TransmissionEngine::nbSpectralPoints)
    .def_property_readonly("nb_grid_points", &chatak_ext::TransmissionEngine::nbGridPoints)
    .def_property_readonly("use_gpu", &chatak_ext::TransmissionEngine::useGpu);
}
