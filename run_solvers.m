clear;
clc;
close all;

% Load parameters
P = parameters();

% Build grid and system
grid = build_grid(P);
[A, b, nodes] = assemble_system(P, grid);

% Initial temperature guess
T0 = P.Tamb * ones(size(b));

% Run the three iterative methods
% Run Jacobi
[T_jacobi, hist_jacobi] = solve_iterative( ...
    A, b, T0, 'jacobi', P.tol, P.maxIter, P.omega, nodes, P);

% Run Gauss-Seidel
[T_gs, hist_gs] = solve_iterative( ...
    A, b, T0, 'gs', P.tol, P.maxIter, P.omega, nodes, P);

% Run SOR
[T_sor, hist_sor] = solve_iterative( ...
    A, b, T0, 'sor', P.tol, P.maxIter, P.omega, nodes, P);

% Plot residual versus iteration
figure;

semilogy(hist_jacobi.res, 'LineWidth', 1.5);
hold on;

semilogy(hist_gs.res, 'LineWidth', 1.5);

semilogy(hist_sor.res, 'LineWidth', 1.5);

xlabel('Iteration');
ylabel('Residual (Infinity Norm)');
title('Residual Convergence of Iterative Methods');

legend('Jacobi', 'Gauss-Seidel', 'SOR', ...
    'Location', 'best');

grid on;
hold off;

% Display iteration counts
fprintf('\nSOLVER CONVERGENCE RESULTS\n');
fprintf('Jacobi iterations: %d\n', length(hist_jacobi.res));
fprintf('Gauss-Seidel iterations: %d\n', length(hist_gs.res));
fprintf('SOR iterations: %d\n', length(hist_sor.res));
