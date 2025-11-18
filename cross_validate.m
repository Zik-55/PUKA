function [bestGamma, bestDelta] = cross_validate(X, y, gammaRange, deltaRange)
    %% Divide the dataset
    num_folds = 5; % Five-fold cross-validation
    epsilon = 0.04;
    cv = cvpartition(size(X, 1), 'KFold', num_folds);
    
    %% Initialization
    bestScore = Inf; 
    bestGamma = 0;
    bestDelta = 0;
   
    %% Traverse all combinations
    for gamma = gammaRange
        for delta = deltaRange
                scores = zeros(num_folds, 1)
                for i = 1:num_folds
                    trainIdx = cv.training(i);
                    testIdx = cv.test(i);
                    
                    X_train = X(trainIdx, :);
                    y_train = y(trainIdx);
                    X_test = X(testIdx, :);
                    y_test = y(testIdx);
                 
                    [alpha_opt, ~, ~] = PU_learning(X_train, y_train,gamma,delta, epsilon);
                    
                   
                    K_test = gaussian_kernel(X_test, X_train);
                    y_pred = sign(K_test * alpha_opt);
                    
                    
                    scores(i) = sum(y_pred ~= y_test) / length(y_test);
                end
              
                avgScore = mean(scores);
                
                %% Updata
                if avgScore < bestScore
                    bestScore = avgScore;
                    bestGamma = gamma;
                    bestDelta = delta;
              
                end
            end
        end
end
