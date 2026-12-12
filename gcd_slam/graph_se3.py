import gtsam
import numpy as np

from gtsam import (
    Pose3,
    NonlinearFactorGraph, Values,
    noiseModel, PriorFactorPose3
)
from gtsam.symbol_shorthand import X


class PoseGraph:
    def __init__(self):
        """Initialize a factor graph for Pose3 nodes with BetweenFactors."""
        self.graph = NonlinearFactorGraph()
        self.values = Values()

        self.relative_noise = noiseModel.Diagonal.Sigmas(np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1]))
        self.anchor_noise = noiseModel.Diagonal.Sigmas([1e-6] * 6)
        self.loop_noise = self.loop_noise_for_rmse(0.15)

        self.initialized_nodes = set()
        self.num_loop_closures = 0  # Just used for debugging and analysis

    def add_homography(self, key, pose):
        """Add a new pose node to the graph."""
        key = X(key)
        if key in self.initialized_nodes:
            print(f"Pose {key} already exists.")
            return
        self.values.insert(key, Pose3(pose))
        self.initialized_nodes.add(key)

    def add_prior_factor(self, key, pose, noise):
        key = X(key)
        if key not in self.initialized_nodes:
            raise ValueError(
                f"Trying to add prior factor for key {key} but it is not in the graph."
            )
        self.graph.add(PriorFactorPose3(key, Pose3(pose), noise))

    def add_between_factor(self, key1, key2, relative_pose, noise):
        """Add a relative Pose3 constraint between two nodes."""
        key1 = X(key1)
        key2 = X(key2)
        if key1 not in self.initialized_nodes or key2 not in self.initialized_nodes:
            raise ValueError(
                f"Both poses {key1} and {key2} must exist before adding a factor."
            )
        factor_index = self.graph.size()
        self.graph.add(
            gtsam.BetweenFactorPose3(key1, key2, Pose3(relative_pose), noise)
        )
        return factor_index

    def remove_factor(self, factor_index):
        self.graph.remove(int(factor_index))

    @staticmethod
    def loop_noise_for_rmse(rmse):
        translation_sigma = float(np.clip(rmse * 1.5, 0.08, 0.4))
        rotation_sigma = float(np.clip(rmse * 0.75, 0.04, 0.2))
        base = noiseModel.Diagonal.Sigmas(
            np.array([rotation_sigma] * 3 + [translation_sigma] * 3)
        )
        return noiseModel.Robust.Create(
            noiseModel.mEstimator.Huber.Create(1.345), base
        )

    @staticmethod
    def native_loop_noise():
        # Overlap-only measurements are provisional until final ICP validates them.
        base = noiseModel.Diagonal.Sigmas(
            np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
        )
        return noiseModel.Robust.Create(
            noiseModel.mEstimator.Huber.Create(1.345), base
        )

    def get_homography(self, node_id):
        """Get the optimized SE3 pose at a specific node."""
        node_id = X(node_id)
        return self.values.atPose3(node_id)

    def optimize(self):
        """Optimize the graph and update estimates."""
        optimizer = gtsam.LevenbergMarquardtOptimizer(self.graph, self.values)
        result = optimizer.optimize()
        self.values = result  # Update values with optimized results

    def print_estimates(self):
        """Print the optimized poses."""
        for key in sorted(self.initialized_nodes):
            print(f"Pose {key}:\n{self.values.atPose3(key)}\n")

    def increment_loop_closure(self):
        """Increment the loop closure count."""
        self.num_loop_closures += 1

    def decrement_loop_closure(self):
        self.num_loop_closures = max(0, self.num_loop_closures - 1)

    def get_num_loops(self):
        """Get the number of loop closures."""
        return self.num_loop_closures
