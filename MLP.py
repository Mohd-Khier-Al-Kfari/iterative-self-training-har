# Paper: Al Kfari, M. K., Moya Rueda, F., and Lüdtke, S. (2027). Iterative Self-Training for Unsupervised Domain Adaptation in Human Activity Recognition. ACM SAC 2027.
# DOI: https://doi.org/10.1145/3863959.3873432
# Attribution and license notices: NOTICE.md

# Imports
import torch
import torchvision
import torch.nn.functional as F
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch import optim
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

# Hyperparameters
in_channels = 1                # change to 3 if you use CIFAR10 dataset
image_size = 28                # change to 32 if you use CIFAR10 dataset
num_classes = 10
lr = 4e-3
batch_size = 128
num_epochs = 5
channel_dim = 128
token_dim = 64
depth = 10
# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Load Data
transforms = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(
            [0.5 for _ in range(in_channels)], [0.5 for _ in range(in_channels)]
                            ),
    ]
                                )

# MNIST Dataset
trainset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transforms)
testset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transforms)

# CIFAR10 Dataset
# trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transforms)
# testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transforms)

train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)
test_loader = DataLoader(testset, batch_size=32, shuffle=False, num_workers=2)

plt.figure(figsize=(10, 10))
for i in range(1, 101, 1):
  plt.subplot(10, 10, i)
  plt.imshow(trainset.data[i], cmap='gray')
  plt.axis('off')
plt.show()



class Patch_Embedding(nn.Module):
    """Patch Embedding layer is nothing but a convolutional layer
       with kernelsize and stride equal to patch size."""
    def __init__(self, in_channels, embedding_dim, patch_size):
        super().__init__()
        self.patch_embedding = nn.Conv2d(in_channels, embedding_dim, patch_size, patch_size)

    def forward(self, x):
        return self.patch_embedding(x)

class MLP(nn.Module):
    """This network applies 2 consecutive fully connected layers and is used
       in Token Mixer and Channel Mixer modules."""
    def __init__(self, dim, intermediate_dim, dropout = 0.):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, intermediate_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(intermediate_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.mlp(x)

class T1(nn.Module):
    """The transformation that is used in Mixer Layer (the T)
       which just swithes the 2nd and the 3rd dimensions and is
       applied before and after Token Mixing MLPs"""
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return torch.permute(x, (0, 2, 1))

class T2(nn.Module):
    """The transformation that is applied right after the patch embedding layer
       and convert it's shape from (batch_size, embedding_dim, sqrt(num_patches), sqrt(num_patches))
       to (batch_size, num_patches, embedding_dim)"""
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return torch.permute(x, (0, 2, 3, 1)).reshape(x.shape[0], -1, x.shape[1])

class MixerLayer(nn.Module):
    """Mixer layer which consists of Token Mixer and Channel Mixer modules
       in addition to skip connections.
       intermediate_output = Token Mixer(input) + input
       final_output = Channel Mixer(intermediate_output) + intermediate_output"""
    def __init__(self, embedding_dim, num_patch, token_intermediate_dim, channel_intermediate_dim, dropout = 0.):
        super().__init__()

        self.token_mixer = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            T1(),
            MLP(num_patch, token_intermediate_dim, dropout),
            T1()
        )

        self.channel_mixer = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            MLP(embedding_dim, channel_intermediate_dim, dropout),
        )

    def forward(self, x):

        x = x + self.token_mixer(x)    # Token mixer and skip connection
        x = x + self.channel_mixer(x)  # channel mixer and skip connection

        return x

class MLPMixer(nn.Module):
    """MLP-Mixer Architecture:
       1-Applies 'Patch Embedding' at first.
       2-Applies 'Mixer Layer' N times in a row.
       3-Performs 'Global Average Pooling'
       4-The learnt features are then passed to the classifier"""
    def __init__(self, in_channels, embedding_dim, num_classes, patch_size, image_size, depth, token_intermediate_dim, channel_intermediate_dim):
        super().__init__()

        assert image_size % patch_size == 0, 'Image dimensions must be divisible by the patch size.'
        self.num_patch =  (image_size// patch_size) ** 2
        self.pe = nn.Sequential(
            Patch_Embedding(in_channels, embedding_dim, patch_size),
            T2(),
        )

        self.mixers = nn.ModuleList([MixerLayer(embedding_dim, self.num_patch, token_intermediate_dim, channel_intermediate_dim) for _ in range(depth)])
        self.layer_norm = nn.LayerNorm(embedding_dim)
        self.classifier = nn.Sequential(nn.Linear(embedding_dim, num_classes))

    def forward(self, x):

        x = self.pe(x)              # Patch Embedding layer
        for mixer in self.mixers:   # Applying Mixer Layer N times
            x = mixer(x)
        x = self.layer_norm(x)
        x = x.mean(dim=1)           # Global Average Pooling

        return self.classifier(x)


X = torch.rand(64, 1, 28, 28) # a batch of 64 samples with 1 channel 28*28 images

pe = Patch_Embedding(1, 128, 4) # patch embedding layer
t1 = T1()                       # switches dimension "2" and "3"
t2 = T2()                       # flat the last 2 dimensions and switch dimension "2" and "3"
ml = MixerLayer(128, 49, 256, 256)

print("Inpput shape:                   ", X.shape)
y1 = pe(X)
print("Patch Embedding output shape:   ", y1.shape)
y2 = t2(y1)
print("T2 transformation output shape: ", y2.shape)
y3 = t1(y2)
print("T1 transformation output shape: ", y3.shape)
y4 = t1(y3)
print("T1 transformation output shape: ", y4.shape)
y5 = ml(y4)
print("Mixer Layer output shape:       ", y5.shape)


model = MLPMixer(in_channels=in_channels, image_size=image_size, patch_size=2, num_classes=10,
                  embedding_dim=channel_dim, depth=depth, token_intermediate_dim=token_dim,
                 channel_intermediate_dim=channel_dim).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)


print("Number of trainable parameters in Million is : ",
      sum(p.numel() for p in model.parameters() if p.requires_grad_)/1e6)


for epoch in range(num_epochs):
    loop = tqdm(enumerate(train_loader), total=len(train_loader), leave=False)
    for batch_index, (images, targets) in loop:
        images = images.to(device)
        targets = targets.to(device)
        logits = model(images)
        loss =  criterion(logits, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # progress bar information updating
        loop.set_description(f"Epoch [{epoch+1}/{num_epochs}]")



# Get accuracy on training & test to see how good our model is
def get_accuracy(loader, model):
    num_correct = 0
    num_samples = 0
    model.eval()

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            _, predictions = logits.max(1)
            num_correct += (predictions == y).sum()
            num_samples += predictions.size(0)

    model.train()
    return num_correct / num_samples


print(f"Accuracy on training set: {get_accuracy(train_loader, model)*100:.2f}")
print(f"Accuracy on test set: {get_accuracy(test_loader, model)*100:.2f}")


import sys
sys.exit("Done :)")


import tensorflow as tf
from tensorflow.keras import layers, Model, Sequential
import numpy as np
#import matplotlib.pyplot as plt
from tensorflow_addons.activations import gelu

print(tf.config.list_physical_devices())

# Hyperparameters
in_channels = 1  # Change to 3 if using CIFAR10
image_size = 28  # Change to 32 if using CIFAR10
num_classes = 10
lr = 4e-3
batch_size = 8
num_epochs = 5
channel_dim = 128
token_dim = 64
depth = 1

# Dataset and DataLoader
def preprocess_image(image, label):
    image = tf.image.resize(image, [image_size, image_size])
    image = tf.cast(image, tf.float32) / 255.0  # Normalize
    image = (image - 0.5) / 0.5  # Scale to [-1, 1]
    return image, label

train_dataset = tf.keras.datasets.mnist.load_data()
(x_train, y_train), (x_test, y_test) = train_dataset

x_train = tf.expand_dims(x_train, axis=-1)
x_test = tf.expand_dims(x_test, axis=-1)

train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train))
train_dataset = train_dataset.map(preprocess_image).shuffle(10000).batch(batch_size)

test_dataset = tf.data.Dataset.from_tensor_slices((x_test, y_test))
test_dataset = test_dataset.map(preprocess_image).batch(batch_size)


"""
# Visualize some data
plt.figure(figsize=(10, 10))
for i in range(100):
    plt.subplot(10, 10, i + 1)
    plt.imshow(x_train[i].numpy().squeeze(), cmap="gray")
    plt.axis("off")
plt.show()
"""
# Custom Layers and Model
class PatchEmbedding(layers.Layer):
    def __init__(self, embedding_dim, patch_size):
        super().__init__()
        self.conv = layers.Conv2D(embedding_dim, kernel_size=patch_size, strides=patch_size)

    def call(self, x):
        return self.conv(x)


class MLP(layers.Layer):
    def __init__(self, dim, intermediate_dim, dropout=0.0):
        super().__init__()
        self.fc1 = layers.Dense(intermediate_dim)
        self.gelu = layers.Activation(gelu)
        self.dropout1 = layers.Dropout(dropout)
        self.fc2 = layers.Dense(dim)
        self.dropout2 = layers.Dropout(dropout)

    def call(self, x):
        x = self.fc1(x)
        x = self.gelu(x)
        x = self.dropout1(x)
        x = self.fc2(x)
        return self.dropout2(x)


class MixerLayer(layers.Layer):
    def __init__(self, embedding_dim, num_patches, token_dim, channel_dim, dropout=0.0):
        super().__init__()
        self.token_mixer = Sequential([
            layers.LayerNormalization(),
            layers.Permute((2, 1)),
            MLP(num_patches, token_dim, dropout),
            layers.Permute((2, 1))
        ])
        self.channel_mixer = Sequential([
            layers.LayerNormalization(),
            MLP(embedding_dim, channel_dim, dropout)
        ])

    def call(self, x):
        x = x + self.token_mixer(x)  # Token Mixing with skip connection
        x = x + self.channel_mixer(x)  # Channel Mixing with skip connection
        return x


class MLPMixer(Model):
    def __init__(self, image_size, patch_size, num_classes, embedding_dim, depth, token_dim, channel_dim):
        super().__init__()
        num_patches = (image_size // patch_size) ** 2

        self.patch_embedding = Sequential([
            PatchEmbedding(embedding_dim, patch_size),
            layers.Reshape((num_patches, embedding_dim))
        ])
        self.mixers = [MixerLayer(embedding_dim, num_patches, token_dim, channel_dim) for _ in range(depth)]
        self.layer_norm = layers.LayerNormalization()
        self.global_pool = layers.GlobalAveragePooling1D()
        self.classifier = layers.Dense(num_classes)


    def call(self, x):
        x = self.patch_embedding(x)
        for mixer in self.mixers:
            x = mixer(x)
        x = self.layer_norm(x)
        x = self.global_pool(x)
        return self.classifier(x)
    """

    def call(self, x):
        print(f"Input shape: {x.shape}")  # Check input shape
        x = self.patch_embedding(x)
        print(f"After patch_embedding: {x.shape}")  # Shape after patch embedding

        for i, mixer in enumerate(self.mixers):
            x = mixer(x)
            print(f"After mixer {i}: {x.shape}")  # Shape after each mixer layer

        x = self.layer_norm(x)
        print(f"After layer_norm: {x.shape}")  # Shape after normalization
        x = self.global_pool(x)
        print(f"After global_pool: {x.shape}")  # Shape after global pooling
        x = self.classifier(x)
        print(f"After classifier: {x.shape}")  # Shape after the final classifier layer

        return x
    """
# Instantiate the model
model = MLPMixer(
    image_size=image_size,
    patch_size=2,
    num_classes=num_classes,
    embedding_dim=channel_dim,
    depth=depth,
    token_dim=token_dim,
    channel_dim=channel_dim
)

# Compile the model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"]
)


# Train the model
history = model.fit(train_dataset, epochs=num_epochs, validation_data=test_dataset)

print(f"Accuracy on training set: {model.evaluate(train_dataset)[1]*100:.2f}")
print(f"Accuracy on test set: {model.evaluate(test_dataset)[1]*100:.2f}")




import tensorflow as tf
from tensorflow.keras import layers, Model, Sequential
import numpy as np
#import matplotlib.pyplot as plt
#from tensorflow_addons.activations import gelu

# Define the MLP layer as a function
def create_mlp_core(x, input_dim, hidden_dim, layer_index, dropout=0.1):
    """
    Creates an MLP block.

    Parameters:
        x (tf.Tensor): Input tensor.
        input_dim (int): Output dimension of the block.
        hidden_dim (int): Hidden dimension of the MLP.
        layer_index (int): Index for naming.
        dropout (float): Dropout rate.

    Returns:
        tf.Tensor: Processed tensor.
    """
    x = tf.keras.layers.Dense(hidden_dim, activation=gelu, name=f"mlp_dense1_{layer_index}")(x)
    x = tf.keras.layers.Dropout(dropout, name=f"mlp_dropout1_{layer_index}")(x)
    x = tf.keras.layers.Dense(input_dim, activation=None, name=f"mlp_dense2_{layer_index}")(x)
    x = tf.keras.layers.Dropout(dropout, name=f"mlp_dropout2_{layer_index}")(x)
    return x

# Define the Token Mixing block
def create_token_mixer(x, num_tokens, token_dim, layer_index, dropout=0.1):
    """
    Creates the token mixer block using the MLP.

    Parameters:
        x (tf.Tensor): Input tensor.
        num_tokens (int): Number of tokens.
        token_dim (int): Hidden dimension for token mixing.
        layer_index (int): Index for naming.
        dropout (float): Dropout rate.

    Returns:
        tf.Tensor: Processed tensor after token mixing.
    """
    residual = x
    x = tf.keras.layers.LayerNormalization(name=f"token_norm_{layer_index}")(x)
    x = tf.keras.layers.Permute((2, 1), name=f"token_permute_{layer_index}")(x)
    x = create_mlp_core(x, np.shape(residual)[1], token_dim, layer_index=f"token_{layer_index}", dropout=dropout)
    x = tf.keras.layers.Permute((2, 1), name=f"token_permute_back_{layer_index}")(x)
    return tf.keras.layers.Add(name=f"token_residual_{layer_index}")([residual, x])

# Define the Channel Mixing block
def create_channel_mixer(x, embedding_dim, channel_dim, layer_index, dropout=0.1):
    """
    Creates the channel mixer block using the MLP.

    Parameters:
        x (tf.Tensor): Input tensor.
        embedding_dim (int): Input embedding dimension.
        channel_dim (int): Hidden dimension for channel mixing.
        layer_index (int): Index for naming.
        dropout (float): Dropout rate.

    Returns:
        tf.Tensor: Processed tensor after channel mixing.
    """
    residual = x
    x = tf.keras.layers.LayerNormalization(name=f"channel_norm_{layer_index}")(x)
    x = create_mlp_core(x, embedding_dim, channel_dim, layer_index=f"channel_{layer_index}", dropout=dropout)
    return tf.keras.layers.Add(name=f"channel_residual_{layer_index}")([residual, x])

# Define a Mixer Layer
def create_mixer_layer(x, num_tokens, embedding_dim, token_dim, channel_dim, layer_index, dropout=0.1):
    """
    Combines token mixer and channel mixer into a Mixer layer.

    Parameters:
        x (tf.Tensor): Input tensor.
        num_tokens (int): Number of tokens.
        embedding_dim (int): Embedding dimension.
        token_dim (int): Hidden dimension for token mixing.
        channel_dim (int): Hidden dimension for channel mixing.
        layer_index (int): Index for naming.
        dropout (float): Dropout rate.

    Returns:
        tf.Tensor: Processed tensor after the Mixer layer.
    """
    x = create_token_mixer(x, num_tokens, token_dim, layer_index, dropout)
    x = create_channel_mixer(x, embedding_dim, channel_dim, layer_index, dropout)
    return x

# Define the MLP-Mixer Model
def create_mlp_mixer_core_model(input_shape, model_name="mlp_mixer_model", num_classes=10, num_tokens=128,
                                embedding_dim=128, depth=4, token_dim=64, channel_dim=128, dropout=0.1, patch_size=2):
    """
    Create the MLP-Mixer model using modular blocks.

    Parameters:
        input_shape (tuple): Input shape (sequence_length, num_channels).
        model_name (str): Model name.
        num_classes (int): Number of output classes.
        num_tokens (int): Number of tokens.
        embedding_dim (int): Embedding dimension.
        depth (int): Number of Mixer layers.
        token_dim (int): Hidden dimension for token mixing.
        channel_dim (int): Hidden dimension for channel mixing.
        dropout (float): Dropout rate.

    Returns:
        tf.keras.Model: MLP-Mixer model.
    """
    num_patches = (input_shape[1] // patch_size) ** 2

    inputs = tf.keras.Input(shape=input_shape, name="input")

    # Embedding layer
    x = tf.keras.layers.Conv2D(embedding_dim, kernel_size=patch_size, strides=patch_size, name="embedding")(inputs)
    x = tf.keras.layers.Reshape((num_patches, embedding_dim))(x)

    # Stacking Mixer layers
    for i in range(depth):
        x = create_mixer_layer(x, num_tokens, embedding_dim, token_dim, channel_dim, layer_index=i, dropout=dropout)

    # Final layers
    x = tf.keras.layers.LayerNormalization(name="final_norm")(x)
    x = tf.keras.layers.GlobalAveragePooling1D(name="global_pooling")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation=None, name="classifier")(x)

    return tf.keras.Model(inputs, outputs, name=model_name)


input_shape = (28, 28, 1)  # Example: 128 time steps, 16 features
model = create_mlp_mixer_core_model(
    input_shape=input_shape,
    num_classes=num_classes,
    num_tokens=128,
    embedding_dim=channel_dim,
    depth=depth,
    token_dim=token_dim,
    channel_dim=channel_dim,
    dropout=0.1,
    patch_size=2
)
model.summary()

# Compile the model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"]
)


# Train the model
history = model.fit(train_dataset, epochs=num_epochs, validation_data=test_dataset)

print(f"Accuracy on training set: {model.evaluate(train_dataset)[1]*100:.2f}")
print(f"Accuracy on test set: {model.evaluate(test_dataset)[1]*100:.2f}")

