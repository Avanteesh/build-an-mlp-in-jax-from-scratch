"""
Build an MLP in JAX from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - make_prng_key
import jax
import jax.numpy as jnp


def make_prng_key(seed):
    # TODO: wrap a Python integer seed into a JAX PRNG key (uint32 array of shape (2,))
    return np.array([0,seed],dtype=np.uint32)

# Step 2 - split_prng_key
import jax

def split_prng_key(key, num):
    # TODO: split `key` into `num` independent subkeys and return them as a (num, 2) array.
    return jax.random.split(key, num)

# Step 3 - sample_normal_matrix
import jax
import jax.numpy as jnp

def sample_normal_matrix(key, shape):
    # TODO: return a jnp array of the given shape with i.i.d. N(0,1) samples drawn from key
    array = jax.random.normal(key, shape)
    return array

# Step 4 - sample_input_features
import jax
import jax.numpy as jnp

def sample_input_features(key, batch_size, num_features):
    """Sample a (batch_size, num_features) standard-normal feature batch."""
    # TODO: draw a batch of random input feature vectors from the PRNG key
    norm_mat = sample_normal_matrix(key, (batch_size,num_features))
    return norm_mat

# Step 5 - assign_class_labels
def assign_class_labels(inputs, num_classes):
    # TODO: return an int32 label per row using the first num_classes feature columns.
    sliced = inputs[:,:num_classes].argmax(axis=-1)
    return sliced

# Step 6 - one_hot_encode_labels
def one_hot_encode_labels(labels, num_classes):
    # TODO: Convert a 1-D array of integer class indices into a 2-D one-hot matrix of shape (batch, num_classes).
    result = jax.numpy.zeros((labels.shape[0], num_classes))
    for i in range(labels.shape[0]):
        label = labels[i]
        result = result.at[i, label].set(1.0)
    return result

# Step 7 - init_linear_layer
import jax
import jax.numpy as jnp

def init_linear_layer(key, in_dim, out_dim, scale=0.1):
    """Return {'W': (in_dim, out_dim), 'b': (out_dim,)} for one dense layer."""
    # TODO: sample W from a scaled normal and set b to zeros, return as a dict.
    w = scale*sample_normal_matrix(key,(in_dim,out_dim))
    b = jnp.zeros((out_dim,))
    return {"W": w, "b": b}

# Step 8 - init_mlp_params
def init_mlp_params(key, layer_sizes, scale=0.1):
    # TODO: build a list of per-layer parameter dicts from adjacent layer sizes.
    layers = []
    subkeys = split_prng_key(key, len(layer_sizes)-1)
    for i in range(len(layer_sizes)-1):
        in_dim, out_dim = layer_sizes[i], layer_sizes[i+1]
        subkey = subkeys[i]
        layers.append(init_linear_layer(subkey, in_dim,out_dim, scale))
    return layers

# Step 9 - linear_forward
def linear_forward(x, layer_params):
    # TODO: compute x @ W + b using layer_params['W'] and layer_params['b'].
    return x @ layer_params["W"]  + layer_params["b"]

# Step 10 - relu_activation
import jax.numpy as jnp


def relu_activation(x):
    """Apply the ReLU activation elementwise to a JAX array."""
    # TODO: return an array of the same shape with negatives replaced by zero.
    f = lambda a: jnp.maximum(0,a)
    return jax.vmap(f,in_axes=0)(x)

# Step 11 - softmax_probabilities
import jax.numpy as jnp

def softmax_probabilities(logits):
    # TODO: convert logits into a numerically stable softmax along the last axis
    logits = logits - jnp.max(logits)
    exp_logits = jnp.exp(logits)
    return exp_logits/jnp.sum(exp_logits,axis=-1,keepdims=True)

# Step 12 - mlp_forward
def mlp_forward(params, x):
    # TODO: run x through all hidden layers with ReLU, then a final linear layer, returning logits.
    logits = None
    h1 = x
    for param in params[:-1]:
        l1 = linear_forward(h1, param)
        logits = relu_activation(l1)
        h1 = logits
    logits = linear_forward(h1, params[-1])
    return logits

# Step 13 - log_softmax_logits
def log_softmax_logits(logits):
    # TODO: return the numerically stable log-softmax of logits along the last axis.
    logits = logits - jnp.max(logits)
    exp_logits = jnp.exp(logits)
    return logits - jnp.log(jnp.sum(exp_logits, axis=-1,keepdims=True))

# Step 14 - cross_entropy_loss
def cross_entropy_loss(logits, one_hot_targets):
    # TODO: return the mean cross-entropy between logits and one-hot targets
    log_p = log_softmax_logits(logits) 
    return -jnp.mean(jnp.sum(log_p*one_hot_targets,axis=-1))

# Step 15 - classification_accuracy
import jax.numpy as jnp

def classification_accuracy(logits, labels):
    """Fraction of rows where argmax(logits) equals the integer label."""
    # TODO: compute predicted classes from logits and compare to labels
    y_label = jnp.argmax(logits, axis=-1)
    return (labels == y_label).mean()

# Step 16 - loss_fn_of_params
import jax
import jax.numpy as jnp

def loss_fn_of_params(params, x, one_hot_targets):
    # TODO: return scalar cross-entropy loss as a function of params, ready for jax.grad
    logits = mlp_forward(params, x)
    criterion = cross_entropy_loss(logits, one_hot_targets)
    return criterion

# Step 17 - compute_param_grads
import jax
import jax.numpy as jnp

def compute_param_grads(params, x, one_hot_targets):
    # TODO: return grad of loss_fn_of_params w.r.t. params using jax.grad
    return jax.grad(loss_fn_of_params, argnums=0)(params, x, one_hot_targets)

# Step 18 - sgd_update_params
import jax
import jax.numpy as jnp

def sgd_update_params(params, grads, lr):
    # TODO: apply one SGD step to every parameter using its gradient and a learning rate
    new_param = []
    for param, grad in zip(params, grads):
        new_param.append({"W": param['W'] -  lr*grad['W'], "b": param['b'] - lr*grad['b']})
    return new_param

# Step 19 - training_step
import jax
import jax.numpy as jnp

def training_step(params, x, one_hot_targets, learning_rate):
    # TODO: compute current loss + grads via the upstream helpers, then SGD-update params.
    criterion = loss_fn_of_params(params, x, one_hot_targets)
    grads = compute_param_grads(params, x, one_hot_targets)
    updated = sgd_update_params(params, grads, learning_rate)
    return updated, criterion

# Step 20 - train_mlp
def train_mlp(params, x, one_hot_targets, learning_rate, num_epochs):
    """Run num_epochs full-batch SGD updates and return the final params."""
    # TODO: run num_epochs full-batch SGD updates via training_step and return final params
    up_param = params.copy()
    for epoch in range(num_epochs):
        up_param, _ = training_step(up_param, x, one_hot_targets, learning_rate)
    return up_param

# Step 21 - predict_classes
def predict_classes(params, x):
    # TODO: run mlp_forward on x and return the argmax class index per row
    logit = mlp_forward(params, x)
    y_pred = jnp.argmax(logit, axis=-1)
    return y_pred

