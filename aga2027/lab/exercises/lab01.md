# Lab 01 - Introduction to PyTorch.

Date: Tuesday, 08 December 2026.

## The Official PyTorch Tutorial

https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html


## Tutorial by Sebastian Raschka - PyTorch in One Hour
https://sebastianraschka.com/teaching/pytorch-1h/

Understanding tenstors section in the tutorial.
https://sebastianraschka.com/teaching/pytorch-1h/#2-understanding-tensors


## Tasks

### Create tensors
1. Create a one-dimensional tensor containing 2, 4, 6, 8.
2. Create an integer tensor of zeros with shape (3, 4).
3. Create a floating-point tensor of ones with shape (2, 3).
4. Create a tensor containing the integers 0 through 9 without typing each value.
5. Create a tensor of five evenly spaced values from 0 to 1, including both endpoints.
6. Set a random seed, then create a (2, 3) tensor of random values. Run the code twice. Do you get the same values?
7. Create a tensor from [[1, 2], [3, 4], [5, 6]]. Print its shape, number of dimensions, number of elements, and data type.

### Index and change tensors
8. Create a tensor from [[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]]. What is its shape?
9. Given x = torch.tensor([10, 20, 30, 40, 50]), extract 40.
10. From a tensor containing 0 through 9, extract the elements at even-numbered indices.
11. Given x = torch.tensor([[1, 2, 3], [4, 5, 6]]), extract its second row.
12. From the same tensor, extract its second column.
13. Create a 3 × 3 tensor of ones. Change only its center element to zero.


### Calculate and compare
14. Add torch.tensor([1, 2, 3]) and torch.tensor([4, 5, 6]) element by element.
15. Multiply every element of torch.tensor([2, 4, 6]) by 3 without changing the original tensor.
16. Multiply torch.tensor([1, 2, 3]) and torch.tensor([4, 5, 6]) element by element.
17. Find the sum and mean of torch.tensor([2.0, 4.0, 6.0, 8.0]).
18. Compare every element of torch.tensor([1, 4, 2, 5]) with 3. Produce a Boolean tensor showing which elements are greater.
19. Use a Boolean mask to extract the values greater than 3 from that tensor.
20. Compare torch.tensor([1, 2, 3]) and torch.tensor([1, 0, 3]) element by element. Then determine whether the two entire tensors are equal.
21. Compare the floating-point values 0.1 + 0.2 and 0.3 using a PyTorch operation intended for approximate equality.


### Work with multiple dimensions
22. Reshape a tensor containing 0 through 11 into shape (3, 4).
23. Transpose a (2, 3) tensor. What is the resulting shape?
24. Given x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), calculate one sum per row and one mean per column.
25. Add torch.tensor([10, 20, 30]) to every row of a (2, 3) tensor. Print the result and explain which dimension was broadcast.


### Explore logits and softmax
For these questions, treat logits as scores for three classes, indexed 0, 1, and 2.

26. Create a logits tensor containing [2.0, 1.0, 0.0]. Which class has the highest score?
27. Apply softmax to those logits along the class dimension. Print the probabilities and check that they sum to approximately 1. PyTorch 2.15 documentation
28. Find the index of the largest logit and the index of the largest softmax probability. Are they the same?
29. Create logits for two examples, each with three class scores, in a tensor of shape (2, 3). Apply softmax across classes and check that each row sums to approximately 1.
30. Add 100 to every value in [2.0, 1.0, 0.0]. Compare the softmax probabilities before and after. What do you observe?
