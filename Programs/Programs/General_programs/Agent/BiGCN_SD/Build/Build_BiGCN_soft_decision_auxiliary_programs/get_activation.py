from torch import nn

def get_activation(activation_name):
    """
    Returns a torch.nn activation function object based on the "activation_name"

    Requirements :
    - "activation_name" must be a string with value between :
        - "SiLU"
        - "ReLU"
    """
    
    if activation_name == 'SiLU':
        return nn.SiLU()
    
    elif activation_name == 'ReLU':
        return nn.ReLU()
    
    # Insert other activation function definition if necessary