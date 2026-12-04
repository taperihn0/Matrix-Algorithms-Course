#include "compress.hpp"
#include "picture.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

template <typename Channel>
double mae_channel(const Channel& original, const Channel& restored) {
    if (original.rows() != restored.rows() || original.cols() != restored.cols())
        throw std::runtime_error("MAE: macierze mają różne rozmiary");

    const std::size_t total = original.rows() * original.cols();
    if (total == 0)
        return 0.0;

    double sum = 0.0;
    for (std::size_t i = 0; i < original.rows(); ++i) {
        for (std::size_t j = 0; j < original.cols(); ++j) {
            sum += std::abs(static_cast<double>(original(i, j)) -
                            static_cast<double>(restored(i, j)));
        }
    }

    return sum / static_cast<double>(total);
}

int main() {
    std::filesystem::path path = "pictures/raw/obrazek2.bmp";
    std::filesystem::path output_dir = "pictures/results";

    std::filesystem::create_directories(output_dir);

    auto img = pic::RGBChannels<double>::load(path);

    std::cout << "Image loaded successfully!\n";

    std::vector<double> r_eigen_val = {
        16770884235.9723, 86.3914, 0.1848
    };

    std::vector<double> g_eigen_val = {
        12531473067.9512, 84.3268, 0.1256
    };

    std::vector<double> b_eigen_val = {
        12218814446.4201, 85.4065, 0.1805
    };

    auto get_deltas = [](const std::vector<double>& eigenvalues) {
        double sigma1 = std::sqrt(eigenvalues.front());
        double sigma_half = std::sqrt(eigenvalues[1]);
        double sigma2k = std::sqrt(eigenvalues.back());

        return std::vector<double>{
            sigma1,
            sigma_half,
            sigma2k,
        };
    };

    auto r_deltas = get_deltas(r_eigen_val);
    auto g_deltas = get_deltas(g_eigen_val);
    auto b_deltas = get_deltas(b_eigen_val);

    std::vector<std::size_t> ranks = {1, 4};

    std::vector<std::string> delta_names = {
        "sigma1",
        "sigma_half",
        "sigma2k"
    };

    for (std::size_t d = 0; d < 3; ++d)
        std::cout << r_deltas[d] << std::endl;

    std::ofstream mae_csv(output_dir / "mae.csv");
    mae_csv << "rank;delta;MAE_R;MAE_G;MAE_B;MAE_RGB\n";
    mae_csv.precision(6);

    for (auto rank : ranks) {
        for (std::size_t d = 0; d < 3; ++d) {

            std::string prefix =
                "r" + std::to_string(rank) + "_" + delta_names[d];

            std::cout << "\nProcessing " << prefix << std::endl;

            auto compressed_r = mutils::compress::compress(
                img.red, r_deltas[d], rank
            );
            auto reconstructed_r =
                mutils::compress::decompress(compressed_r);
            pic::save_bmp_channel(
                output_dir / (prefix + "_R.bmp"),
                reconstructed_r
            );

            auto compressed_g = mutils::compress::compress(
                img.green, g_deltas[d], rank
            );
            auto reconstructed_g =
                mutils::compress::decompress(compressed_g);
            pic::save_bmp_channel(
                output_dir / (prefix + "_G.bmp"),
                reconstructed_g
            );

            auto compressed_b = mutils::compress::compress(
                img.blue, b_deltas[d], rank
            );
            auto reconstructed_b =
                mutils::compress::decompress(compressed_b);
            pic::save_bmp_channel(
                output_dir / (prefix + "_B.bmp"),
                reconstructed_b
            );

            double mae_r = mae_channel(img.red, reconstructed_r);
            double mae_g = mae_channel(img.green, reconstructed_g);
            double mae_b = mae_channel(img.blue, reconstructed_b);
            double mae_rgb = (mae_r + mae_g + mae_b) / 3.0;

            std::cout << "MAE R: " << mae_r
                      << " | G: " << mae_g
                      << " | B: " << mae_b
                      << " | RGB: " << mae_rgb << std::endl;

            mae_csv << rank << ';' << delta_names[d] << ';'
                    << mae_r << ';' << mae_g << ';'
                    << mae_b << ';' << mae_rgb << '\n';

            pic::RGBChannels<double> reconstructed{
                std::move(reconstructed_r),
                std::move(reconstructed_g),
                std::move(reconstructed_b)
            };

            pic::save_bmp(
                output_dir / (prefix + "_RGB.bmp"),
                reconstructed
            );

            std::cout << "Saved: " << prefix << std::endl;
        }
    }

    std::cout << "\nAll images compressed successfully!" << std::endl;

    return 0;
}