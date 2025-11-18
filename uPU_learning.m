
function [alpha_opt, xi_p_opt,xi_u_opt] = uPU_learning(X, y, gamma, delta, B, majority_class)
   % majority_class: 1 for positive dominance, -1 for negative dominance

   n = size(X, 1); 
   pos_idx = find(y == 1);  
   neg_idx = find(y == -1);  
   
   pos_idx = pos_idx(randperm(length(pos_idx)));
   p = round(0.6 * length(pos_idx));
   p_labels= pos_idx(1:p); 

   U= [X(pos_idx(p+1:end), :); X(neg_idx, :)];
   u =size([y(pos_idx(p+1:end)); y(neg_idx)],1);

 
   % K= gaussian_kernel(X, X);
   K=linearKernel(X);


   Phi_p = K(p_labels, :); 
   [~, sort_order_p] = sort(p_labels);
   Phi_p = Phi_p(sort_order_p, :); 
   unlabeled_idx = setdiff(1:n, p_labels);
   Phi_u= K(unlabeled_idx, :);
   [~, sort_order_u] = sort(unlabeled_idx); 
   Phi_u = Phi_u(sort_order_u, :);


   %% Kernel matrix Frobenius norm
   K_F = norm(K, 'fro');

   %% Grid search for parameters
   num_folds = 5; 
   gamma_range = [10^(-1), 10^(0), 10^(1), 10^(2), 10^(3)];
   gamma = grid_search_gamma(X, y, gamma_range, num_folds);

   %% QP optimization
    Q = 2 * (K_F * (K' * K) - K' * K * K + 0.5 * (K' * K));
    H = blkdiag(Q, zeros(p), zeros(u));
    H = (H + H') / 2;  
    S = [zeros(n, 1); (gamma/p) * ones(p, 1); (delta/u) * ones(u, 1)];

    % Inequality constraints
    if majority_class == 1  % case 1
        G = [
            -Phi_p, -eye(p), zeros(p, u);
            -Phi_u, zeros(u, p), -eye(u);
             Phi_u, zeros(u, p), -eye(u);
            -(1/n) * ones(1, n) * K, zeros(1, p), zeros(1, u) 
        ];
        m = [
            -ones(p, 1);
            -ones(u, 1);
            -ones(u, 1);
            -B
        ];
    else  % case 2
        G = [
            -Phi_p, -eye(p), zeros(p, u);
            -Phi_u, zeros(u, p), -eye(u);
             Phi_u, zeros(u, p), -eye(u);
             (1/n) * ones(1, n) * K, zeros(1, p), zeros(1, u)  
        ];
        m = [
            -ones(p, 1);
            -ones(u, 1);
            -ones(u, 1);
            -B
        ];
    end
    % Lower bound constraint
   q = [-Inf * ones(n, 1); zeros(p, 1); zeros(u, 1)];


    % quadprog

   options = optimoptions('quadprog', ...
    'Display', 'iter', ...  
    'MaxIterations', 1000, ...
    'StepTolerance', 1e-3, ...
    'OptimalityTolerance', 1e-3, ...
    'Algorithm', 'interior-point-convex');

 
   [x_opt, ~, exitflag, output] = quadprog(H, S, G, m, [], [], q, [], [], options);
    
   
   
   alpha_opt = x_opt(1:n);
   xi_p_opt = x_opt(n+1:n+p);
   xi_u_opt = x_opt(n+p+1:end);

   alpha_p_opt = alpha_opt(p_labels); 
   alpha_u_opt = alpha_opt(unlabeled_idx);

   alpha_p_opt_sorted = alpha_p_opt(sort_order_p);
   alpha_u_opt_sorted = alpha_u_opt(sort_order_u);

   alpha_opt_sorted = zeros(size(alpha_opt));
   alpha_opt_sorted(p_labels) = alpha_p_opt_sorted;
   alpha_opt_sorted(unlabeled_idx) = alpha_u_opt_sorted;
end

