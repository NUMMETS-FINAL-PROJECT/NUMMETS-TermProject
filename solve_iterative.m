function [T, hist] = solve_iterative(A, b, T0, method, tol, maxIter, omega, nodes, P)

N = length(b);

T = T0(:);
b = b(:);

hist.res = zeros(maxIter, 1);
hist.dT = zeros(maxIter, 1);

% Check input dimensions
if length(T) ~= N || size(A,1) ~= N || size(A,2) ~= N
    error('Incompatible dimensions of A, b, and T0.');
end

if length(nodes.type) ~= N || length(nodes.rho) ~= N
    error('Node information does not match system size.');
end

% Check diagonal entries
if any(diag(A) == 0)
    error('A contains a zero diagonal entry.');
end

% Check solver method
if ~any(strcmpi(method, {'jacobi', 'gs', 'sor'}))
    error('Unknown method. Use jacobi, gs, or sor.');
end

% Check SOR relaxation factor
if strcmpi(method, 'sor')
    if omega <= 0 || omega >= 2
        error('SOR omega must be between 0 and 2.');
    end
end

% Iterative solution
for k = 1:maxIter

    Told = T;

    for i = 1:N

        % Dirichlet boundary node
        if nodes.type(i) == 1
            T(i) = b(i) / A(i,i);
            continue;
        end

        % Select values for the iteration method
        if strcmpi(method, 'jacobi')
            Tref = Told;
        else
            Tref = T;
        end

        % Calculate neighboring contribution
        sigma = A(i,:) * Tref - A(i,i) * Tref(i);

        % Calculate local linear temperature estimate
        Tnb = (b(i) - sigma) / A(i,i);

        % Calculate radiative boundary temperature
        if nodes.rho(i) > 0

            beta = nodes.rho(i) / A(i,i);

            [Tp, ~] = radiative_bc( ...
                Tnb, P, P.tolBC, Tnb, beta);

        else
            Tp = Tnb;
        end

        % Update temperature
        if strcmpi(method, 'sor')
            T(i) = Told(i) + omega * (Tp - Told(i));
        else
            T(i) = Tp;
        end

    end

    % Calculate nonlinear residual
    F = A*T - b + nodes.rho .* (T.^4 - P.Tamb^4);

    % Record convergence history
    hist.res(k) = norm(F, inf);
    hist.dT(k) = norm(T - Told, inf);

    % Check convergence
    if hist.dT(k) < tol && hist.res(k) < tol
        break;
    end

end

% Remove unused history entries
hist.res = hist.res(1:k);
hist.dT = hist.dT(1:k);

% Display warning if convergence was not achieved
if k == maxIter && (hist.dT(k) >= tol || hist.res(k) >= tol)
    warning('Solver reached maximum iterations before convergence.');
end

end
