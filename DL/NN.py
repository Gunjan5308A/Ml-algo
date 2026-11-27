def quick_NN(components, input_shape, output_shape):
    model_layer = ""
    for i in range(len(components)):
        model_layer += "nn." + str(i) + ", "

    model = "import torch.nn as nn \nmodel = nn.Sequential({model_layer})"
    return model

