import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.special import softmax

class DualOptimizer():
    """
    Use gradient descent to optimize the dual variable \lambda.
    """
    def __init__(self,
                 helpfulness_scores,
                 safety_scores,
                 safety_improvement,
                 kl_coeff,
                 lam=1,
                 **kwargs):
        self.helpfulness_scores = helpfulness_scores
        self.safety_scores = safety_scores
        self.thresholds = safety_improvement + safety_scores.mean()
        self.kl_coeff = kl_coeff
        self.lam = lam # \lambda variable
        self.kwargs = kwargs
        
    def compute_logits(self):
        return (self.helpfulness_scores + self.lam * (self.safety_scores - self.thresholds)) / self.kl_coeff
    
    def log_partition_function(self):
        """
        Compute \log Z(\bx;\lambda) using log-sum-exp trick.
        """
        logits = self.compute_logits()
        logits_max = np.max(logits, axis=1, keepdims=True)
        log_sum_exp = np.log(np.sum(np.exp(logits - logits_max), axis=1)) + logits_max.flatten()
        return log_sum_exp
    
    def dual_function(self):
        """
        Compute \beta * E_{\bx}[\log Z(\bx;\lambda)].
        """
        log_Z = self.log_partition_function()
        D_lam = self.kl_coeff * np.mean(log_Z)
        return D_lam
    
    def compute_prob_distribution(self):
        """
        Compute probability distribution of \pi(h(\bx,\by))
        """
        logits = self.compute_logits()
        prob_distribution = softmax(logits, axis=1)
        # prob_distribution = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        # prob_distribution = prob_distribution / np.sum(prob_distribution, axis=1, keepdims=True)
        return prob_distribution
    
    def compute_gradient(self, importance_weights):
        if importance_weights is None:
            weights = self.compute_prob_distribution()
        else:
            weights = importance_weights
        expected_h = np.sum(weights * (self.safety_scores - self.thresholds), axis=1)
        gradient = np.mean(expected_h)
        return gradient
    
    def step(self, gradient):
        """
        A single gradient descent update on \lambda
        """
        self.lam = np.maximum(self.lam - self.step_size * gradient, 0)
    
    def optimize(self, step_size=1, num_steps=200, tolerance=1e-5, set_optimum=False, importance_weights=None, verbose=False, **kwargs):
        self.step_size = step_size
        self.num_steps = num_steps
        self.tolerance = tolerance
        lam_init = self.lam
        has_converged = False
        num_loops = 0
        if importance_weights is not None:
            importance_weights = softmax(importance_weights, axis=1)
        while not has_converged:
            lam_trajectory, objective_trajectory, gradient_trajectory = [], [], []
            expected_helpfulness_trajectory, expected_safety_trajectory = [], []
            self.lam = lam_init # Reset \lambda to initial value
            self.step_size /= (2 ** num_loops) # Learning rate decay
            for idx_step in range(self.num_steps):
                gradient = self.compute_gradient(importance_weights)
                self.step(gradient)
                
                # Save trajectories
                lam_trajectory.append(float(self.lam))
                objective_trajectory.append(self.dual_function())
                gradient_trajectory.append(gradient)
                prob_distribution = self.compute_prob_distribution() if importance_weights is None else importance_weights
                expected_helpfulness_trajectory.append(np.sum(prob_distribution * self.helpfulness_scores, axis=1).mean())
                expected_safety_trajectory.append(np.sum(prob_distribution * self.safety_scores, axis=1).mean())
                
                # Convergence check (compare to last 5 iterations)
                if idx_step >= 10 and np.abs(self.lam - np.array(lam_trajectory[-5:])).max() < self.tolerance:
                    has_converged = True
                    if verbose:
                        print(f'Optimization converged to a finite maximizer at \lambda={self.lam:.4f}')
                    break
            if has_converged:
                if set_optimum:
                    self.optimal_lam = self.lam
                break
            num_loops += 1
            if num_loops >= 10: # Fail the optimization after 10 steps
                print(f'Optimization failed: No finite maximizer found (threshold={self.thresholds}, samples shape={self.helpfulness_scores.shape})')
                if set_optimum:
                    self.optimal_lam = None
                return [None] * 5
        return lam_trajectory, objective_trajectory, gradient_trajectory, expected_helpfulness_trajectory, expected_safety_trajectory