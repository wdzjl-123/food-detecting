import torch
import torch.nn.functional as F
import os

def prepare_semantic_negatives(config):
    """
    Calculates and saves the top-K most semantically similar classes for each class,
    to be used as hard negatives during training.
    """
    embeddings_path = config['embeddings_path']
    output_path = config['output_path']
    top_k = config['top_k']

    print("--- Preparing Semantic Hard Negatives ---")
    print(f"Loading class embeddings from: {embeddings_path}")

    if not os.path.exists(embeddings_path):
        raise FileNotFoundError(
            f"Embeddings file not found at {embeddings_path}.\n"
            f"Please ensure you have the 'class_embeddings.pt' file in the correct directory."
        )

    # Load the pre-computed CLIP text embeddings for all classes
    class_embeddings = torch.load(embeddings_path)
    num_classes = class_embeddings.shape[0]
    print(f"Found embeddings for {num_classes} classes.")

    # Normalize embeddings to unit vectors for cosine similarity calculation
    class_embeddings = F.normalize(class_embeddings, p=2, dim=1)

    # Calculate the cosine similarity matrix between all class embeddings
    # The result is a (num_classes, num_classes) matrix
    similarity_matrix = torch.matmul(class_embeddings, class_embeddings.T)

    # We don't want to select the class itself as its own negative
    # So, we set the diagonal to a very low value to exclude it from top-k selection
    similarity_matrix.fill_diagonal_(-1.0)

    # Get the top-K most similar classes for each class
    # `torch.topk` returns (values, indices)
    _, top_k_indices = torch.topk(similarity_matrix, k=top_k, dim=1)

    print(f"Successfully identified top-{top_k} hard negatives for each class.")

    # Save the resulting tensor of indices
    torch.save(top_k_indices, output_path)
    print(f"Semantic negatives saved to: {output_path}")
    print("Preparation complete.")

    # Optional: Print some examples to verify
    print("\nExample: Top hard negatives for class 0:", top_k_indices[0].tolist())
    print("Example: Top hard negatives for class 1:", top_k_indices[1].tolist())
    print("Example: Top hard negatives for class 10:", top_k_indices[10].tolist())


if __name__ == '__main__':
    # Configuration for the preparation script
    config = {
        # Path to the input file containing class text embeddings
        'embeddings_path': 'gourmetnet_v2_contrastive/class_embeddings.pt',
        
        # Path to save the output tensor of negative indices
        'output_path': 'gourmetnet_v2_contrastive/semantic_negatives.pt',
        
        # Number of hard negatives to find for each class
        'top_k': 5 
    }
    
    prepare_semantic_negatives(config)
