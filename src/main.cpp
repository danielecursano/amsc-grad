#include <iostream>
#include "tensor.hpp"
#include <cmath>
#include "extra/GetPot.hpp"

using namespace tensor::ops;

/**
 * @brief Simple feedforward neural network implementing the Model interface.
 *
 * This class demonstrates a standard fully connected feedforward network
 * with multiple hidden layers and a single output. It follows the
 * `tensor::nn::Model` interface, exposing a forward pass (`operator()`)
 * and a method to access trainable parameters (`getParams()`).
 *
 * Key points for implementing custom models:
 * - Always inherit from `tensor::nn::Model<T>`.
 * - Implement the forward pass via `operator()(const TensorS<T>& input)`.
 * - Expose all trainable parameters using `getParams()` so that optimizers
 *   like Adam can access and update them automatically.
 * - Maintain proper gradient tracking for all parameters.
 *
 * This class may be implemented in header files in the future.
 *
 **/
template <Numeric T>
struct FeedForwardNN : tensor::nn::Model<T> {

    tensor::nn::Linear<T> linear1;
    tensor::nn::Linear<T> linear2;
    tensor::nn::Linear<T> linear3;
    tensor::nn::Linear<T> linear4;
    tensor::nn::Linear<T> linear5;

    FeedForwardNN(Tensor<T>::shape_type hidden_size) 
        : linear1(2, hidden_size, 0.1),
          linear2(hidden_size, hidden_size, 0.1),
          linear3(hidden_size, hidden_size, 0.1),
          linear4(hidden_size, hidden_size, 0.1),
          linear5(hidden_size, 1, 0.1)
          {}

    TensorS<T> operator()(const TensorS<T> &input) const override {
        return linear5(tanh(linear4(tanh(linear3(tanh(linear2(tanh(linear1(input)))))))));
    }

    std::vector<TensorS<T>> getParams() const override {
        std::vector<TensorS<T>> params;

        auto append = [&](const std::vector<TensorS<T>>& p) {
            params.insert(params.end(), p.begin(), p.end());
        };

        append(linear1.getParams());
        append(linear2.getParams());
        append(linear3.getParams());
        append(linear4.getParams());
        append(linear5.getParams());

        return params;
    }

};

/**
 * Demonstrates a physics-informed neural network to solve a 2d Laplace problem.
 *
 * This example uses a simple feedforward neural network implemented with the tensor library.
 * It approximates the solution to a 2d Laplace problem on a domain [-1, 1] x [-1, 1] with Dirichlet
 * boundary conditions.
 *
 * The code workflow is as follows:
 * 1. Sets the random seed for reproducibility.
 * 2. Defines the exact solution (x^2 - y^2 = 0).
 * 3. Creates the training dataset of Nc collocation points and Nb boundary points.
 * 4. Initializes the neural network parameters and define the forward model.
 * 5. Defines the mean squared error loss and PDE loss.
 * 6. Uses the Adam optimizer to train the network.
 * 7. Generates a grid of points for validation and post-processing data for the python notebook.
 */
int main(int argc, char* argv[]) {
    using T = double;

    GetPot parser("pinn_config.dat");
    GetPot cmd(argc, argv);

    if (cmd.search("--help")) {
        std::cout << "Usage: ./pinn [--epochs=<num_epochs>] [--lr=<learning_rate>] [--verbose]\n";
        std::cout << "Additional parameters can be set in pinn_config.dat\n";
        return 0;
    }

    // Size of hidden layers in the nn
    size_t hidden_size = parser("hidden_size", 20);

    // Number of interior points and boundary points
    size_t N_collocation = parser("N_collocation", 400);
    size_t N_boundaries = parser("N_boundaries", 120);

    // Coefficients for PDE and boundary loss in the total loss formula:
    // L_tot = lambda_pde * PDE_loss + lambda_boundary * B_loss
    T lambda_pde = parser("lambda_pde", 1.0f);
    T lambda_boundary = parser("lambda_boundary", 10.0f);

    // Training parameters
    int epochs = cmd("--epochs", parser("epochs", 1000));
    T lr = cmd("--lr", parser("learning_rate", 2e-4));
    T pde_fd_step = parser("pde_fd_step", 1e-3);

    if (epochs <= 0) {
        throw std::runtime_error("epochs must be positive");
    }
    if (lr <= 0) {
        throw std::runtime_error("learning rate must be positive");
    }
    if (pde_fd_step <= 0) {
        throw std::runtime_error("pde_fd_step must be positive");
    }

    bool verbose = cmd.search("--verbose");
    int OUTPUT_INTERVAL = verbose ? 1 : std::max(1, epochs / 10);

    std::cout << "========================================\n";
    std::cout << "Running 2D Laplace PINN problem\n";
    std::cout << "----------------------------------------\n";
    std::cout << "Collocation points: " << N_collocation << "\n";
    std::cout << "Boundary points: " << N_boundaries << "\n";
    std::cout << "Learning rate: " << lr << "\n";
    std::cout << "Loss weights: lambda_pde = " << lambda_pde
              << ", lambda_boundary = " << lambda_boundary << "\n";
    std::cout << "Training epochs: " << epochs << "\n";
    std::cout << "========================================\n";

    tensor::set_seed(32);

    // Define the exact solution of the PDE: u(x, y) = x^2 - y^2
    auto real_solution = [](auto x, auto y) {
        return x*x - y*y;
    };

    // Dataset
    // Collection points uniformly sampled in [-1, 1] x [-1, 1]
    auto x = tensor::uniform<T>({N_collocation, 2}, -1.0 + pde_fd_step, 1.0 - pde_fd_step, false);

    size_t Nb_side = N_boundaries / 4;
    auto x_boundaries = tensor::uniform<T>({N_boundaries, 2}, -1.f, 1.f, false);
    x_boundaries->metadata.name = "Boundary points";

    for (size_t i = 0; i < N_boundaries; ++i) {
        if (i < Nb_side) {
            x_boundaries->data[i*2] = -1.f;
        }
        else if (i < 2 * Nb_side) {
            x_boundaries->data[i*2] = +1.f;
        }
        else if (i < 3 * Nb_side) {
            x_boundaries->data[i*2 + 1] = -1.f;
        }
        else {
            x_boundaries->data[i*2 + 1] = +1.f;
        }
    }

    auto boundary_target = tensor::zeros<T>({N_boundaries, 1}, false);
    for (size_t i = 0; i < N_boundaries; ++i) {
        boundary_target->data[i] = real_solution(
                x_boundaries->data[i*2],
                x_boundaries->data[i*2+1]
        );
    }

    // Neural network
    FeedForwardNN<T> model(hidden_size);

    // Lambda function to compute MSE loss
    auto mse_loss = [](auto pred, auto target) {
        return mean(pow(pred + (-1.)*target, 2));
    };
    auto shifted_input = [](const TensorS<T>& input, size_t column, T delta) {
        auto shifted = tensor::make_tensor<T>(input->shape, input->data, false);
        const size_t rows = input->shape[0];
        const size_t cols = input->shape[1];
        if (column >= cols) {
            throw std::runtime_error("shifted_input received an invalid column");
        }
        for (size_t i = 0; i < rows; ++i) {
            shifted->data[i * cols + column] += delta;
        }
        return shifted;
    };

    // Adam init
    T beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weight_decay = 1e-3;
    auto optim = tensor::optim::Adam<T>(model.getParams(), lr, beta1, beta2, eps, weight_decay);

    // File where to store the history of the training
    std::ofstream history("history.csv");
    if (!history.is_open()) {
        throw std::runtime_error("Failed to open output file");
    }
    history << "history,pde_loss,boundary_loss,total_loss\n";

    // Training loop
    for (int epoch = 0; epoch < epochs; ++epoch) {
        optim.zero_grad();

        auto perm = tensor::random_perm(N_collocation);
        x->permute_rows(perm);   // Permuting the rows of the train dataset

        auto x_plus = shifted_input(x, 0, pde_fd_step);
        auto x_minus = shifted_input(x, 0, -pde_fd_step);
        auto y_plus = shifted_input(x, 1, pde_fd_step);
        auto y_minus = shifted_input(x, 1, -pde_fd_step);

        auto pred_center = model(x);
        auto d2u_dx2 = (model(x_plus) + (-2.0) * pred_center + model(x_minus)) * (1.0 / (pde_fd_step * pde_fd_step));
        auto d2u_dy2 = (model(y_plus) + (-2.0) * pred_center + model(y_minus)) * (1.0 / (pde_fd_step * pde_fd_step));
        auto pde_loss = mean(pow(d2u_dx2 + d2u_dy2, 2));
        pde_loss->metadata.name = "pde_loss";
        
        // Boundary loss
        auto perm_bound = tensor::random_perm(N_boundaries); // Permuting the rows of the train dataset
        x_boundaries->permute_rows(perm_bound);
        boundary_target->permute_rows(perm_bound);

        auto pred_bound = model(x_boundaries);
        auto boundary_loss = mse_loss(pred_bound, boundary_target);

        // Total loss
        auto total_loss = lambda_pde * pde_loss + lambda_boundary * boundary_loss;
        total_loss->metadata.name = "Total loss";

        // Backpropagation and parameter update
        total_loss->backward();
        optim.step();

        // Logging
        if (epoch % OUTPUT_INTERVAL == 0) {
            std::cout << "Epoch: " << epoch << ", PDE loss: "
                      << pde_loss->data[0] << ", Data loss: "
                      << boundary_loss->data[0] << ", Total loss: "
                      << total_loss->data[0] << std::endl;
        }

        history << epoch << ","
                << pde_loss->data[0] << ","
                << boundary_loss->data[0] << ","
                << total_loss->data[0] << std::endl;

    }

    history.close();

    // Validation step
    size_t n = 100;
    size_t N = n*n;

    double h = 2.0 / (n-1);

    auto validation_points = tensor::zeros<T>({N, 2});
    size_t idx = 0;
    for (size_t i = 0; i < n; ++i) {
        T x = -1.0 + i * h;
        for (size_t j = 0; j < n; ++j) {
            T y = -1.0 + j * h;
            validation_points->data[idx*2] = x;
            validation_points->data[idx*2+1] = y;
            ++idx;
        }
    }

    std::ofstream file("output.csv");
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open output file");
    }
    file << "x,y,u,true_u\n";
    auto output = model(validation_points);
    for (size_t i = 0; i < N; ++i) {
        file << validation_points->data[i*2] << ","
        << validation_points->data[i*2 + 1] << ","
        << output->data[i] << ","
        << real_solution(validation_points->data[i*2], validation_points->data[i*2+1]) << "\n";
    }
    file << std::endl;
    file.close();

    return 0;
}
