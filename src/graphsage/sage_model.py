# Purpose: Implement the plain PyTorch two-layer mean GraphSAGE encoder, sparse mean aggregation, and label-free link-prediction training for A12a.
# Inputs: Graph-only float node feature matrices, scipy/torch sparse row-normalized neighbor matrices, and unique positive directed account-pair indices.
# Outputs: A trained GraphSAGE encoder, per-epoch link-prediction losses, and detached output embeddings with fixed seed determinism.
# How to run: Imported by src/graphsage/step_run_graphsage.py and tests/test_graphsage.py; no graph library beyond torch/scipy is used.
# Used by: the A12a GraphSAGE baseline; training never reads labels, balances, raw IDs as features, or test steps.

# Use numpy for deterministic negative sampling and pair-code validation.
import numpy as np

# Use scipy.sparse to recognize and convert the capped neighbor matrix.
from scipy import sparse

# Use plain PyTorch tensors and modules for the GraphSAGE encoder and link loss.
import torch

# Use PyTorch neural-network layers and functional losses.
import torch.nn as nn

# Use functional ReLU and BCE-with-logits implementations.
import torch.nn.functional as F

# Fix the hidden layer width from the pre-registered specification.
HIDDEN_DIM = 32

# Fix the output embedding dimension from the pre-registered specification.
OUTPUT_DIM = 16

# Fix the number of unsupervised link-prediction epochs.
EPOCHS = 10

# Fix the Adam learning rate from the specification.
LEARNING_RATE = 0.01

# Fix the deterministic seed for initialization and negative sampling.
SEED = 2026


# Convert a scipy sparse matrix into a coalesced PyTorch COO sparse tensor.
def scipy_to_torch_sparse(matrix, dtype=torch.float32, device=None):
    # Require a genuine scipy sparse matrix so dense arrays do not hide memory costs.
    if not sparse.issparse(matrix):
        # Report the sparse-input contract violation.
        raise ValueError("neighbor_matrix must be a scipy sparse matrix")
    # Convert to COO so row/column indices are explicit for torch sparse tensors.
    coo = matrix.tocoo()
    # Stack row and column index arrays into the two-row COO index layout.
    indices = torch.tensor(np.vstack((coo.row, coo.col)), dtype=torch.long, device=device)
    # Copy sparse values into a torch tensor with the requested floating dtype.
    values = torch.tensor(coo.data, dtype=dtype, device=device)
    # Build the sparse COO tensor with the exact square matrix shape.
    tensor = torch.sparse_coo_tensor(
        indices,
        values,
        size=tuple(int(value) for value in coo.shape),
        dtype=dtype,
        device=device,
        check_invariants=False,
    )
    # Coalesce duplicate entries so sparse multiplication is deterministic.
    return tensor.coalesce()


# Multiply dense node features by the sparse row-normalized neighbor mean matrix.
def mean_aggregate_sparse(features, neighbor_matrix):
    # Accept either a torch tensor or a numpy-like feature matrix.
    if not torch.is_tensor(features):
        # Convert plain arrays to float32 tensors for the encoder path.
        features_tensor = torch.as_tensor(features, dtype=torch.float32)
    # Keep an existing tensor but require a floating dtype.
    else:
        # Copy only when a dtype conversion is needed.
        features_tensor = features if features.is_floating_point() else features.float()
    # Require a two-dimensional node-by-feature matrix.
    if features_tensor.ndim != 2:
        # Report the feature shape problem.
        raise ValueError("features must be a 2D node-by-feature matrix")
    # Convert scipy sparse inputs once; reuse a prebuilt torch sparse matrix directly.
    if sparse.issparse(neighbor_matrix):
        # Build a torch sparse tensor aligned with the feature device and dtype.
        sparse_tensor = scipy_to_torch_sparse(
            neighbor_matrix,
            dtype=features_tensor.dtype,
            device=features_tensor.device,
        )
    # Accept an already converted torch sparse tensor for repeated encoder passes.
    elif torch.is_tensor(neighbor_matrix):
        # Ensure the tensor is sparse and aligned with the feature device and dtype.
        sparse_tensor = neighbor_matrix
        # Convert CSR-style sparse tensors to COO because sparse.mm consumes COO/CSR portably.
        if sparse_tensor.layout != torch.sparse_coo:
            # Convert to COO for broad CPU sparse multiplication support.
            sparse_tensor = sparse_tensor.to_sparse_coo()
        # Match the feature device and dtype without altering the sparse graph structure.
        sparse_tensor = sparse_tensor.to(
            device=features_tensor.device,
            dtype=features_tensor.dtype,
        )
        # Coalesce entries to keep aggregation deterministic.
        sparse_tensor = sparse_tensor.coalesce()
    # Refuse any other neighbor representation.
    else:
        # Report the unsupported neighbor matrix type.
        raise ValueError("neighbor_matrix must be scipy sparse or a torch sparse tensor")
    # Require a square neighbor matrix matching the node count.
    if tuple(sparse_tensor.shape) != (features_tensor.shape[0], features_tensor.shape[0]):
        # Report the adjacency/feature shape mismatch.
        raise ValueError(
            f"neighbor matrix shape {tuple(sparse_tensor.shape)} does not match node count {features_tensor.shape[0]}"
        )
    # Compute row-normalized sparse neighbor means as sparse matrix multiplication.
    return torch.sparse.mm(sparse_tensor, features_tensor)


# Implement the two-layer mean-aggregating GraphSAGE encoder in plain PyTorch.
class GraphSAGEMean(nn.Module):
    # Store fixed input, hidden, and output dimensions and explicit weight parameters.
    def __init__(self, input_dim, hidden_dim=HIDDEN_DIM, output_dim=OUTPUT_DIM):
        # Initialize the parent module for parameter registration.
        super().__init__()
        # Record the input node feature dimension for validation and metadata.
        self.input_dim = int(input_dim)
        # Record the hidden layer width for metadata.
        self.hidden_dim = int(hidden_dim)
        # Record the output embedding dimension for metadata.
        self.output_dim = int(output_dim)
        # Create the layer-1 self-transformation weight for node features.
        self.self_weight1 = nn.Parameter(torch.empty(self.input_dim, self.hidden_dim))
        # Create the layer-1 neighbor-mean transformation weight for node features.
        self.neighbor_weight1 = nn.Parameter(torch.empty(self.input_dim, self.hidden_dim))
        # Create the single layer-1 bias from the specification.
        self.bias1 = nn.Parameter(torch.zeros(self.hidden_dim))
        # Create the layer-2 self-transformation weight for hidden representations.
        self.self_weight2 = nn.Parameter(torch.empty(self.hidden_dim, self.output_dim))
        # Create the layer-2 neighbor-mean transformation weight for hidden representations.
        self.neighbor_weight2 = nn.Parameter(torch.empty(self.hidden_dim, self.output_dim))
        # Create the single layer-2 bias from the specification.
        self.bias2 = nn.Parameter(torch.zeros(self.output_dim))
        # Initialize weights deterministically from the current seeded torch RNG.
        self.reset_parameters()

    # Initialize transformation weights with Xavier uniform and zero biases.
    def reset_parameters(self):
        # Initialize the layer-1 self weight.
        nn.init.xavier_uniform_(self.self_weight1)
        # Initialize the layer-1 neighbor weight.
        nn.init.xavier_uniform_(self.neighbor_weight1)
        # Initialize the layer-1 bias to zero.
        nn.init.zeros_(self.bias1)
        # Initialize the layer-2 self weight.
        nn.init.xavier_uniform_(self.self_weight2)
        # Initialize the layer-2 neighbor weight.
        nn.init.xavier_uniform_(self.neighbor_weight2)
        # Initialize the layer-2 bias to zero.
        nn.init.zeros_(self.bias2)

    # Encode node features through two time-safe mean-aggregation layers.
    def forward(self, features, neighbor_matrix):
        # Compute the capped row-normalized neighbor mean of input features.
        aggregated1 = mean_aggregate_sparse(features, neighbor_matrix)
        # Combine self and neighbor signals in layer 1 and apply ReLU.
        hidden = F.relu(
            features @ self.self_weight1
            + aggregated1 @ self.neighbor_weight1
            + self.bias1
        )
        # Compute the capped row-normalized neighbor mean of hidden representations.
        aggregated2 = mean_aggregate_sparse(hidden, neighbor_matrix)
        # Combine self and neighbor hidden signals in layer 2 without an output activation.
        return (
            hidden @ self.self_weight2
            + aggregated2 @ self.neighbor_weight2
            + self.bias2
        )


# Encode embeddings without gradients using the trained GraphSAGE model.
def encode_embeddings(model, features, neighbor_matrix):
    # Put the encoder in evaluation mode for deterministic inference.
    model.eval()
    # Convert plain arrays to float32 tensors once.
    features_tensor = (
        features
        if torch.is_tensor(features)
        else torch.as_tensor(features, dtype=torch.float32)
    )
    # Convert or align the sparse neighbor matrix once.
    if sparse.issparse(neighbor_matrix):
        # Build a torch sparse tensor aligned with inference features.
        sparse_tensor = scipy_to_torch_sparse(
            neighbor_matrix,
            dtype=features_tensor.dtype,
            device=features_tensor.device,
        )
    # Reuse a torch sparse neighbor tensor when provided.
    elif torch.is_tensor(neighbor_matrix):
        # Convert to COO when needed and align device/dtype.
        sparse_tensor = (
            neighbor_matrix
            if neighbor_matrix.layout == torch.sparse_coo
            else neighbor_matrix.to_sparse_coo()
        )
        # Match feature dtype and device before multiplication.
        sparse_tensor = sparse_tensor.to(
            device=features_tensor.device,
            dtype=features_tensor.dtype,
        ).coalesce()
    # Refuse unsupported neighbor representations.
    else:
        # Report the neighbor input contract violation.
        raise ValueError("neighbor_matrix must be scipy sparse or a torch sparse tensor")
    # Run inference without building an autograd graph.
    with torch.no_grad():
        # Return detached embeddings on the feature device.
        return model(features_tensor, sparse_tensor).detach()


# Sample deterministic negative directed account pairs that are non-self and not positive.
def _sample_negative_codes(node_count, positive_codes, sample_count, rng):
    # Require at least two nodes so a non-self negative pair can exist.
    if node_count < 2:
        # Report the impossible negative-sampling graph.
        raise ValueError("negative sampling requires at least two nodes")
    # Count all possible directed non-self pairs.
    possible_pairs = int(node_count) * int(node_count - 1)
    # Refuse a graph where every possible pair is already positive.
    if int(positive_codes.size) >= possible_pairs:
        # Report the absence of valid negatives.
        raise ValueError("no negative directed pairs remain for link prediction")
    # Allocate the exact number of requested negative pair codes.
    negative_codes = np.empty(int(sample_count), dtype=np.int64)
    # Track how many valid negative codes have been filled.
    filled = 0
    # Rejection-sample in deterministic batches until all negatives are filled.
    while filled < sample_count:
        # Request exactly the remaining count so RNG turns are reproducible.
        batch_size = int(sample_count - filled)
        # Draw sender indices uniformly over all nodes.
        senders = rng.integers(0, node_count, size=batch_size, dtype=np.int64)
        # Draw recipient indices uniformly over all nodes.
        recipients = rng.integers(0, node_count, size=batch_size, dtype=np.int64)
        # Encode directed pairs into unique int64 pair codes.
        codes = senders * int(node_count) + recipients
        # Exclude self-loop pairs from negative sampling.
        valid = senders != recipients
        # Exclude already-positive directed pairs using sorted-code search.
        if positive_codes.size:
            # Locate insertion positions in the sorted positive-code array.
            positions = np.searchsorted(positive_codes, codes)
            # Clamp positions so indexing remains valid at the right edge.
            clamped = np.minimum(positions, positive_codes.size - 1)
            # Mark pairs that collide with an existing positive pair as invalid.
            valid &= positive_codes[clamped] != codes
        # Keep only valid negative codes from this batch.
        accepted = codes[valid]
        # Copy as many accepted codes as still fit.
        take = min(int(sample_count - filled), int(accepted.size))
        # Store accepted codes in deterministic draw order.
        negative_codes[filled : filled + take] = accepted[:take]
        # Advance the fill counter.
        filled += take
    # Return exactly one sampled negative per requested positive pair.
    return negative_codes


# Train the GraphSAGE encoder with unsupervised link prediction using a fixed seed.
def train_link_prediction(
    features,
    neighbor_matrix,
    positive_pairs,
    hidden_dim=HIDDEN_DIM,
    output_dim=OUTPUT_DIM,
    epochs=EPOCHS,
    learning_rate=LEARNING_RATE,
    seed=SEED,
):
    # Convert node features to a contiguous float32 torch tensor.
    features_tensor = (
        features.detach().clone().to(dtype=torch.float32)
        if torch.is_tensor(features)
        else torch.as_tensor(features, dtype=torch.float32)
    )
    # Require a two-dimensional node-by-feature matrix.
    if features_tensor.ndim != 2:
        # Report the invalid feature shape.
        raise ValueError("features must be a 2D node-by-feature matrix")
    # Require finite node features before training.
    if not bool(torch.isfinite(features_tensor).all()):
        # Report non-finite features.
        raise ValueError("features contain non-finite values")
    # Read the node count from the feature rows.
    node_count = int(features_tensor.shape[0])
    # Convert scipy sparse neighbor matrix building once for all epochs.
    if sparse.issparse(neighbor_matrix):
        # Build a torch sparse COO tensor with exact node shape.
        neighbor_tensor = scipy_to_torch_sparse(
            neighbor_matrix,
            dtype=features_tensor.dtype,
            device=features_tensor.device,
        )
    # Accept a prebuilt sparse torch neighbor tensor directly.
    elif torch.is_tensor(neighbor_matrix):
        # Convert CSR to COO when necessary and align dtype/device.
        neighbor_tensor = (
            neighbor_matrix
            if neighbor_matrix.layout == torch.sparse_coo
            else neighbor_matrix.to_sparse_coo()
        )
        # Match features and keep the graph non-differentiable.
        neighbor_tensor = neighbor_tensor.to(
            device=features_tensor.device,
            dtype=features_tensor.dtype,
        ).coalesce()
    # Refuse unsupported neighbor representations.
    else:
        # Report the invalid neighbor matrix type.
        raise ValueError("neighbor_matrix must be scipy sparse or a torch sparse tensor")
    # Require the neighbor matrix to be square and match node count.
    if tuple(neighbor_tensor.shape) != (node_count, node_count):
        # Report the shape mismatch.
        raise ValueError(
            f"neighbor matrix shape {tuple(neighbor_tensor.shape)} does not match node count {node_count}"
        )
    # Convert positive directed pairs to a CPU int64 numpy matrix for validation and deduplication.
    if torch.is_tensor(positive_pairs):
        # Detach and copy positive pairs to numpy.
        pair_values = positive_pairs.detach().cpu().numpy()
    # Copy plain pair arrays directly.
    else:
        # Convert lists/arrays to numpy.
        pair_values = np.asarray(positive_pairs)
    # Require a two-column pair matrix.
    if pair_values.ndim != 2 or pair_values.shape[1] != 2:
        # Report the invalid pair shape.
        raise ValueError("positive_pairs must have shape (n_pairs, 2)")
    # Cast pair indices to int64 after validating integer-like values.
    if not np.isfinite(pair_values).all():
        # Report non-finite pair indices.
        raise ValueError("positive_pairs contain non-finite values")
    # Convert to int64 for node-index arithmetic.
    pair_values = pair_values.astype(np.int64)
    # Require all positive endpoints to exist in the node set.
    if pair_values.size and (
        int(pair_values.min()) < 0 or int(pair_values.max()) >= node_count
    ):
        # Report out-of-range node indices.
        raise ValueError("positive_pairs contain out-of-range node indices")
    # Refuse self-loop positive pairs because negatives exclude self loops.
    if pair_values.size and bool((pair_values[:, 0] == pair_values[:, 1]).any()):
        # Report the self-loop pair contract violation.
        raise ValueError("positive_pairs must not contain self loops")
    # Collapse duplicate directed positive pairs into sorted unique code order.
    if pair_values.size:
        # Encode each directed pair uniquely using the node count.
        pair_codes = (
            pair_values[:, 0].astype(np.int64) * node_count
            + pair_values[:, 1].astype(np.int64)
        )
        # Sort and deduplicate positive pair codes deterministically.
        positive_codes = np.unique(pair_codes)
    # Handle an empty positive-pair input explicitly.
    else:
        # Use an empty int64 code array so validation below can fail clearly.
        positive_codes = np.zeros(0, dtype=np.int64)
    # Require at least one positive link for a link-prediction loss.
    if positive_codes.size == 0:
        # Report the missing positive links.
        raise ValueError("positive_pairs must contain at least one non-self pair")
    # Decode sorted positive sender indices.
    positive_senders = positive_codes // node_count
    # Decode sorted positive recipient indices.
    positive_recipients = positive_codes % node_count
    # Require positive epochs.
    if int(epochs) < 1:
        # Report the invalid epoch count.
        raise ValueError("epochs must be positive")
    # Require a positive learning rate.
    if float(learning_rate) <= 0.0:
        # Report the invalid learning rate.
        raise ValueError("learning_rate must be positive")
    # Seed torch locally so repeated calls reproduce identical initialization and training.
    with torch.random.fork_rng(devices=[]):
        # Seed all CPU torch RNG behavior with the fixed pre-registered seed.
        torch.manual_seed(int(seed))
        # Build the two-layer mean GraphSAGE encoder.
        model = GraphSAGEMean(
            int(features_tensor.shape[1]),
            hidden_dim=hidden_dim,
            output_dim=output_dim,
        )
        # Build Adam with the fixed learning rate and no weight decay.
        optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
        # Create one local numpy RNG stream for deterministic negative sampling.
        rng = np.random.default_rng(int(seed))
        # Prepare torch tensors for sorted unique positive senders and recipients.
        positive_sender_tensor = torch.as_tensor(positive_senders, dtype=torch.long)
        # Prepare torch tensors for sorted unique positive recipients.
        positive_recipient_tensor = torch.as_tensor(positive_recipients, dtype=torch.long)
        # Store one scalar loss per epoch in training order.
        losses = []
        # Run the fixed number of unsupervised epochs.
        for _epoch in range(int(epochs)):
            # Sample one deterministic negative pair per unique positive pair.
            negative_codes = _sample_negative_codes(
                node_count,
                positive_codes,
                int(positive_codes.size),
                rng,
            )
            # Decode negative sender indices.
            negative_senders = torch.as_tensor(negative_codes // node_count, dtype=torch.long)
            # Decode negative recipient indices.
            negative_recipients = torch.as_tensor(negative_codes % node_count, dtype=torch.long)
            # Clear gradients from the previous epoch.
            optimizer.zero_grad(set_to_none=True)
            # Encode all nodes through the two GraphSAGE layers.
            embeddings = model(features_tensor, neighbor_tensor)
            # Score positive links with dot products of sender and recipient embeddings.
            positive_logits = (
                embeddings[positive_sender_tensor] * embeddings[positive_recipient_tensor]
            ).sum(dim=1)
            # Score sampled negative links with dot products.
            negative_logits = (
                embeddings[negative_senders] * embeddings[negative_recipients]
            ).sum(dim=1)
            # Concatenate positive and negative link logits for one BCE objective.
            logits = torch.cat([positive_logits, negative_logits])
            # Build binary targets without using any fraud label: positives are ones, negatives zeros.
            targets = torch.cat(
                [
                    torch.ones_like(positive_logits),
                    torch.zeros_like(negative_logits),
                ]
            )
            # Compute mean binary cross-entropy with logits over all pairs.
            loss = F.binary_cross_entropy_with_logits(logits, targets)
            # Backpropagate the unsupervised link-prediction loss.
            loss.backward()
            # Apply one deterministic Adam update.
            optimizer.step()
            # Record the detached scalar epoch loss.
            losses.append(float(loss.detach().cpu().item()))
        # Switch to evaluation mode for final embeddings.
        model.eval()
        # Compute final node embeddings without autograd.
        with torch.no_grad():
            # Run one final encoder pass on the same features and neighbor graph.
            final_embeddings = model(features_tensor, neighbor_tensor).detach()
    # Return the trained model, epoch losses, and final detached embeddings.
    return model, losses, final_embeddings
