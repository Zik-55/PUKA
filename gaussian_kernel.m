%% Gaussian kernel function
function K = gaussian_kernel_matrix(X, zeta)
    zeta=0.5; %can be hyperparameter search
    n = size(X, 1);
    dist_matrix = pdist2(X, X, 'euclidean').^2;
    K = exp(-dist_matrix / (2 * zeta^2));
end





