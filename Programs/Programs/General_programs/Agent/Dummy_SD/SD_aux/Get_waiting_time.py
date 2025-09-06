import torch

from .Get_fireable import Get_fireable_transitions_based_on_cost_only
from ....Upstream.upstream import Upstream

class Get_minimal_waiting_time():
   def __init__(self):
      """
       - Select the hardware over which the output of the
        __call__ method will be assigned.

        - Initialize the auxiliary object "get_fireable_transitions_based_on_cost_only"
         to manage the operations of finding the fireable transitions based on the cost criteria only
      """

      self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
      self.get_fireable_transitions_based_on_cost_only = Get_fireable_transitions_based_on_cost_only()
      self.upstream = Upstream()

   def __call__(self, state_graph):
      """
      Returns the minimal waiting time to wait so that at least one transition be fireable

      Requirements :
      - "system" must be a "System" object.
      - "hard_firing_decision" must be a "Number of transitions x 1" sized tensor corresponding to the firing sequence associated
      to the current system's update
      """

      # Get the state_graph attributes that is necessary to compute the place leave delay and clone it
      # to prevent unintentionnal modifications
      place_feature_matrix = state_graph.place_feature_matrix.clone()
      place_to_transition_incidence_matrix = state_graph.place_to_transition_incidence_matrix.clone()
      transition_to_place_incidence_matrix = state_graph.transition_to_place_incidence_matrix.clone()

      # Get the "is <transition> has the necessary token ressources to be fired" info
      fireable_transitions_based_on_cost_only = self.get_fireable_transitions_based_on_cost_only(state_graph)

      # Get the "is <place> upstream to a fireable transition info"
      relevant_places = torch.zeros(len(place_feature_matrix))
      for transition_index, is_fireable in enumerate(fireable_transitions_based_on_cost_only):
         if is_fireable:
            upstream_places = self.upstream(current_node_type = "transition",
                                            target_node_type = "place",
                                            place_to_transition_incidence_matrix = place_to_transition_incidence_matrix,
                                            transition_to_place_incidence_matrix = transition_to_place_incidence_matrix,
                                            length = 1,
                                            node_index = transition_index)
            
            relevant_places += upstream_places.int()
      relevant_places = relevant_places.bool()


      # The minimal waiting time is the minimal waiting time necessary to fire one transition
      waiting_time = torch.min(place_feature_matrix[relevant_places, 2] - state_graph.place_feature_matrix[relevant_places, 1])

      # If waiting_time<0 it means that all transition are already fireable hence the model should not wait
      if waiting_time<0:
         return torch.tensor(0, device = self.device)
      
      return waiting_time

