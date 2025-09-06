import torch

class Place_feature_matrix():
    """
    Auxiliary object to build the "State_graph".
    Build the "place_feature_matrix" of the "State_graph"
    accordingly to what is written in the report
    """

    def __init__(self):
        """
        Select the hardware over which the output of the
        __call__ method will be assigned.
        """

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def __call__(self,
                marking,
                patience,
                temporisation,
                urgency,
                ):
        
        """
        Returns a "Number of places x 4" torch.tensor containing :
         - the marking of each places in the first column
         - the patience of each places in the second column 
         - the temporisation of each places in the third column 
         - the urgency of each places in the fourth column 
        
        Requirements :
        - marking must be a "Number of places x 1" sized tensor containing the 
        marking of each places
        - patience must be a "Number of places x 1" sized tensor containing the 
        patience of each places
        - temporisation must be a "Number of places x 1" sized tensor containing the 
        temporisation of each places
        - urgency must be a "Number of places x 1" sized tensor containing the 
        urgency of each places

        """

        # Build the place_feature_matrix by concatenation
        place_feature_matrix = torch.cat(
                                        [
                                        marking.clone().detach().unsqueeze(1),
                                        patience.clone().detach().unsqueeze(1),
                                        temporisation.clone().detach().unsqueeze(1),
                                        urgency.clone().detach().unsqueeze(1)
                                        ],
                                        dim =  1).squeeze()
        
        
        return place_feature_matrix.to(self.device)



