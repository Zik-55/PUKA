function best_gamma = grid_search_gamma(X, y, gamma_range, num_folds)
    %% Initialization
    best_gamma = gamma_range(1);
    best_error = Inf;  

   
    indices = crossvalind('Kfold', y, num_folds);
    
    %% Traverse all candidate gamma values
    for gamma = gamma_range
        cv_error = 0;  
        
     %% Cross validation
        for fold = 1:num_folds
            
            test_idx = (indices == fold);
            train_idx = ~test_idx;
            
            X_train_fold = X(train_idx, :);
            y_train_fold = y(train_idx);
            X_val_fold = X(test_idx, :);
            y_val_fold = y(test_idx);
            
            %% Ridge regression
            beta = (X_train_fold' * X_train_fold + gamma * eye(size(X_train_fold, 2))) \ (X_train_fold' * y_train_fold);
            
            y_pred = X_val_fold * beta;
            
            %% Mean Squared Error
            cv_error = cv_error + mean((y_val_fold - y_pred).^2);
        end
        
        cv_error = cv_error / num_folds;
        
        %% Updata gamma
        if cv_error < best_error
            best_error = cv_error;
            best_gamma = gamma;
        end
    end
end
