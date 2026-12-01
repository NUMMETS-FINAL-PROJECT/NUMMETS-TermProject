function T = solve_gauss_jordan(A, b)


N = length(b);
b = b(:);

% Check dimensions
if size(A,1) ~= size(A,2) || size(A,1) ~= N
    error('Matrix dimensions do not match.');
end

% Create augmented matrix
M = [full(A), b];

for i = 1:N

    % Partial pivoting
    [~, p] = max(abs(M(i:N, i)));
    p = p + i - 1;

    % Check for singular matrix
    if abs(M(p,i)) < 1e-12
        error('Matrix is singular or nearly singular.');
    end

    % Swap rows
    M([i p], :) = M([p i], :);

    % Normalize pivot row
    M(i,:) = M(i,:) / M(i,i);

    % Eliminate other rows
    for j = 1:N
        if j ~= i
            factor = M(j,i);
            M(j,:) = M(j,:) - factor*M(i,:);
        end
    end
end

% Extract solution
T = M(:,end);

end
