import torch

# Create a 0D tensor (scalar)
tensor0d = torch.tensor(1)

# Create a 1D tensor (vector)
tensor1d = torch.tensor([1, 2, 3])

# Create a 2D tensor (matrix)
tensor2d = torch.tensor([[1, 2], [3, 4]])

# Create a 3D tensor
tensor3d = torch.tensor([
    [[1, 2], [3, 4]],
    [[5, 6], [7, 8]]
])
# Print all tensors
print("0D Tensor:")
print(tensor0d)

print("\n1D Tensor:")
print(tensor1d)

print("\n2D Tensor:")
print(tensor2d)

print("\n3D Tensor:")
print(tensor3d)

# Print dimensions
print("\nTensor Dimensions:")
print("0D:", tensor0d.ndim)
print("1D:", tensor1d.ndim)
print("2D:", tensor2d.ndim)
print("3D:", tensor3d.ndim)

# Print shapes
print("\nTensor Shapes:")
print("0D:", tensor0d.shape)
print("1D:", tensor1d.shape)
print("2D:", tensor2d.shape)
print("3D:", tensor3d.shape)
