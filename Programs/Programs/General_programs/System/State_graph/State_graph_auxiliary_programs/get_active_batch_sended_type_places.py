def get_active_batch_sended_type_places(
                                    place_is_batch_sended_type,
                                    marking
                                    ):
        """
        Returns a "Number of places x 1" boolean sized torch.tensor containing the 
        "is <place> a 'batch_sended' type place that does not contain a token" info

        Requirements :
        - "place_is_batch_sended_type" must be a "Number of places x 1" boolean sized torch.tensor containing the 
        "is <place> a 'batch_sended' type place" info 
        - "marking" must be a "Number of places x 1" sized torch.tensor containing the marking of each place
        """
        
        # Clone the place_is_batch_sended_type to prevent unwanted modifications on it
        is_active_batch_sended_type = place_is_batch_sended_type.clone()

        # Remove the 'batch_sended' type places that contains some tokens
        is_active_batch_sended_type[marking.squeeze()>0] = False

        
        return is_active_batch_sended_type