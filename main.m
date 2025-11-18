clear all
clc


%% Load dataset
load('data.mat');
n = size(X,1); 
d = size(X,2); 

%% Parameters
gamma =10;
delta = 10; %can be grid search
epsilon = 0.04;
num_folds = 5;
% gamma_range = [10^(-1), 10^(0), 10^(1), 10^(2), 10^(3)];
% delta_range = [10^(-1), 10^(0), 10^(1), 10^(2), 10^(3)];
% epsilon_range = [0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14,0.16];
K = linearKernel(X);
% K= gaussian_kernel(X, X);

%% Prepare positive set and unlabeled set
pos_idx = find(y == 1); 
neg_idx = find(y == -1); 

pos_idx = pos_idx(randperm(length(pos_idx)));
p = round(0.6 * length(pos_idx)); 
p_labels = pos_idx(1:p); 

U = [X(pos_idx(p+1:end), :); X(neg_idx, :)];
u = size([y(pos_idx(p+1:end)); y(neg_idx)],1); 

labeled_pos = X(p_labels, :);

unlabeled_idx = setdiff(1:n, p_labels);
unlabeled_samples = X(unlabeled_idx, :);

%% Plot initial PU setting
figure;
scatter(labeled_pos(:,1), labeled_pos(:,2), 100, 'r', 's', 'filled', 'MarkerEdgeColor', 'k'); 
hold on;
scatter(unlabeled_samples(:,1), unlabeled_samples(:,2), 100, 'b', 'o');
legend('Positive samples', 'Unlabeled samples');
title('PU learning');
xlabel('Feature 1');
ylabel('Feature 2');
grid on;
hold off;


%% Training model
[alpha_opt, xi_p_opt, xi_u_opt] = PU_learning(X, y, gamma, delta, epsilon);  % Model 1
%[alpha_opt, xi_p_opt,xi_u_opt] = uPU_learning(X, y, gamma, delta, B, majority_class); % Model 2

%% Calculate the predicted value
f = K * alpha_opt;

%% Calculate the weight vector
w = X' * alpha_opt;

%% Plot decision boundary
x1_min = min(X(:,1)) - 1;
x1_max = max(X(:,1)) + 1;
x2_min = min(X(:,2)) - 1;
x2_max = max(X(:,2)) + 1;


[x1Grid, x2Grid] = meshgrid(linspace(x1_min, x1_max, 200), ...
                            linspace(x2_min, x2_max, 200));


X_grid = [x1Grid(:), x2Grid(:)];
f_grid = X_grid * w;
pred_grid = reshape(f_grid, size(x1Grid));


figure;
class_mask = pred_grid > 0;
imagesc([x1_min, x1_max], [x2_min, x2_max], class_mask);
colormap([0.9 0.9 1; 0.9 1 0.9]); 
hold on;
set(gca, 'YDir', 'normal');


if abs(w(2)) > 1e-10
    x1_boundary = [x1_min, x1_max];
    x2_boundary = - (w(1)/w(2)) * x1_boundary;
    plot(x1_boundary, x2_boundary, 'k-', 'LineWidth', 2, 'DisplayName', 'Decision boundary');
else
    x1_boundary = 0;
    plot([x1_boundary, x1_boundary], [x2_min, x2_max], 'k-', 'LineWidth', 2, 'DisplayName', 'Decision boundary');
end


pred_labels = sign(f);

correct_pos = (pred_labels == 1) & (y == 1);
correct_neg = (pred_labels == -1) & (y == -1);
wrong_pos = (pred_labels == 1) & (y == -1);
wrong_neg = (pred_labels == -1) & (y == 1);


legend_items = {};
h_legend = [];

% Plot positive samples for correct classification
if any(correct_pos)
    h1 = scatter(X(correct_pos,1), X(correct_pos,2), 80, 'r', 'o', 'filled', 'MarkerEdgeColor', 'k');
    legend_items{end+1} = 'Positive samples for correct classification';
    h_legend = [h_legend, h1];
end

% Plot negative samples for correct classification  
if any(correct_neg)
    h2 = scatter(X(correct_neg,1), X(correct_neg,2), 80, 'b', 'o', 'filled', 'MarkerEdgeColor', 'k');
    legend_items{end+1} = 'Negative samples for correct classification';
    h_legend = [h_legend, h2];
end

% Plot positive samples for error classification
if any(wrong_pos)
    h3 = scatter(X(wrong_pos,1), X(wrong_pos,2), 100, 'r', 'x', 'LineWidth', 3);
    legend_items{end+1} = 'Positive samples for error classification';
    h_legend = [h_legend, h3];
end

% Plot negative samples for error classification
if any(wrong_neg)
    h4 = scatter(X(wrong_neg,1), X(wrong_neg,2), 100, 'b', 'x', 'LineWidth', 3);
    legend_items{end+1} = 'Negative samples for error classification';
    h_legend = [h_legend, h4];
end


h_boundary = findobj(gca, 'DisplayName', 'Decision boundary');
if ~isempty(h_boundary)
    legend_items = ['Decision boundary', legend_items];
    h_legend = [h_boundary(1), h_legend];
end


if ~isempty(legend_items)
    legend(h_legend, legend_items, 'Location', 'best');
end

%% Performance
accuracy = sum(sign(f) == y) / length(y);
accuracy_text = sprintf('Accuracy: %.2f%%', accuracy * 100);
text(x1_min + 0.1*(x1_max-x1_min), x2_max - 0.1*(x2_max-x2_min), ...
     accuracy_text, 'FontSize', 12, 'Color', 'k', 'BackgroundColor', 'w', ...
     'EdgeColor', 'k');

title('PU Learning classification result and decision boundary');
xlabel('Feature 1');
ylabel('Feature 2');
grid on;
axis([x1_min, x1_max, x2_min, x2_max]);
hold off;

pred_lab = (pred_labels + 1) / 2;
y_labels = (y + 1) / 2;
result = performance(y_labels, pred_lab);
fprintf('F-score: %.2f\n\n', result * 100);

%%
fprintf(' w: [%.4f, %.4f]\n', w(1), w(2));
fprintf('Decision boundary: %.4f*x1 + %.4f*x2 = 0\n', w(1), w(2));