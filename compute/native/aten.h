#pragma once

#include "rust/cxx.h"
#include <ATen/core/Tensor.h>
#include <memory>

namespace lightforest {
struct Placement;
struct Conv2d;
struct CudaProperties;
enum class Interpolation : uint8_t;
enum class Padding : uint8_t;
enum class Init : uint8_t;
enum class DType : uint8_t;
enum class Binary : uint8_t;
enum class Unary : uint8_t;
enum class Reduction : uint8_t;
enum class Join : uint8_t;
enum class Partition : uint8_t;
using Handle = at::Tensor;
using Tensor = std::unique_ptr<Handle>;
using Shape = rust::Slice<const int64_t>;

uint8_t cuda_count();
uint8_t cuda_current();
CudaProperties cuda_properties(uint8_t);
void cuda_synchronize(uint8_t);
Placement device(const Handle&);
Tensor create(Init, Shape, DType, Placement);
Tensor arange(double, double, double, DType, Placement);
DType dtype(const Handle&);
Tensor from_values(rust::Slice<const double>, DType, Placement);
Tensor load_bytes(rust::Slice<const uint8_t>, Shape, DType, DType, Placement);
void copy_pixels(Handle&, size_t, rust::Slice<const uint8_t>);
rust::Slice<const uint8_t> bytes(const Handle&);
rust::Vec<int64_t> sizes(const Handle&);
rust::Vec<int64_t> strides(const Handle&);
int64_t offset(const Handle&);
bool aliases(const Handle&, const Handle&);
Tensor view(const Handle&, Shape, Shape, int64_t);
Tensor to(const Handle&, Placement, DType);
Tensor binary(Binary, const Handle&, const Handle&);
Tensor interpolate(const Handle&, Shape, Interpolation, bool);
Tensor grid_sample(const Handle&, const Handle&, Interpolation, Padding, bool);
Tensor conv2d(const Handle&, const Handle&, const Conv2d&);
Tensor conv2d_bias(const Handle&, const Handle&, const Handle&, const Conv2d&);
Tensor batch_norm(const Handle&, const Handle&, const Handle&, const Handle&, const Handle&, double);
Tensor linear(const Handle&, const Handle&);
Tensor linear_bias(const Handle&, const Handle&, const Handle&);
Tensor rms_norm(const Handle&, const Handle&, double);
Tensor unary(Unary, const Handle&);
Tensor clamp(const Handle&, double, double);
Tensor pow(const Handle&, double);
Tensor softmax(const Handle&, int64_t);
Tensor reduce(Reduction, const Handle&, Shape, bool);
void append(std::vector<Handle>&, const Handle&);
Tensor join(Join, const std::vector<Handle>&, int64_t);
std::unique_ptr<std::vector<Handle>> partition(Partition, const Handle&, int64_t, int64_t);
Tensor attention(const Handle&, const Handle&, const Handle&);
Tensor reshape(const Handle&, Shape);
Tensor permute(const Handle&, Shape);
Tensor expand(const Handle&, Shape);
Tensor squeeze(const Handle&, Shape);
Tensor unsqueeze(const Handle&, int64_t);
Tensor flatten(const Handle&, int64_t, int64_t);
Tensor transpose(const Handle&, int64_t, int64_t);
Tensor slice(const Handle&, int64_t, int64_t, int64_t, int64_t);
Tensor select(const Handle&, int64_t, int64_t);
Tensor gather(const Handle&, int64_t, const Handle&);
Tensor contiguous(const Handle&);
Tensor duplicate(const Handle&);
Tensor retain(const Handle&);
void unpack_nvfp4(const Handle&, const Handle&, const Handle&, int64_t, Handle&);
void copy_columns(Handle&, int64_t, const Handle&);
rust::Vec<double> values(const Handle&);
}
