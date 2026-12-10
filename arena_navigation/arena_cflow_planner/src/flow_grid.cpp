#include "arena_cflow_planner/flow_grid.hpp"

#include <yaml-cpp/yaml.h>
#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace arena_cflow_planner
{

namespace
{

constexpr double kPi = 3.141592653589793238462643383279502884;
const std::array<double, kTotalBins> kZeroBins{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

struct StepSpec
{
  int dr;
  int dc;
  double unit_len;
  double theta;
  std::array<double, kHeadingBins> w_co;
  std::array<double, kHeadingBins> w_opp;
};

const std::array<StepSpec, 8> & precomputedSteps() noexcept
{
  static const std::array<StepSpec, 8> steps = []() {
    constexpr std::array<std::pair<int, int>, 8> raw{{
      {0, 1}, {1, 0}, {1, 1}, {1, -1},
      {0, -1}, {-1, 0}, {-1, -1}, {-1, 1}
    }};
    const auto centres = binCenters();
    std::array<StepSpec, 8> out{};
    for (std::size_t s = 0; s < raw.size(); ++s) {
      const int dr = raw[s].first;
      const int dc = raw[s].second;
      const double th = std::atan2(static_cast<double>(dr), static_cast<double>(dc));
      out[s].dr = dr;
      out[s].dc = dc;
      out[s].unit_len = std::hypot(static_cast<double>(dc), static_cast<double>(dr));
      out[s].theta = th;
      for (int b = 0; b < kHeadingBins; ++b) {
        const double cosd = std::cos(centres[b] - th);
        out[s].w_co[b] = 0.5 * (1.0 + cosd);
        out[s].w_opp[b] = 0.5 * (1.0 - cosd);
      }
    }
    return out;
  }();
  return steps;
}

uint16_t readLE16(const uint8_t * p) noexcept
{
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t readLE32(const uint8_t * p) noexcept
{
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

struct NpyArray
{
  std::vector<int> shape;
  std::string descr;
  std::vector<double> values;
};

NpyArray parseNpyBytes(const uint8_t * bytes, std::size_t size, const std::string & label)
{
  if (size < 10 || std::memcmp(bytes, "\x93NUMPY", 6) != 0) {
    throw std::runtime_error("Invalid .npy header in " + label);
  }
  const uint8_t major = bytes[6];
  std::size_t header_offset = 0;
  std::size_t header_len = 0;
  if (major == 1) {
    header_len = readLE16(bytes + 8);
    header_offset = 10;
  } else if (major == 2 || major == 3) {
    if (size < 12) {
      throw std::runtime_error("Truncated v2 .npy header in " + label);
    }
    header_len = readLE32(bytes + 8);
    header_offset = 12;
  } else {
    throw std::runtime_error("Unsupported .npy major version in " + label);
  }
  if (header_offset + header_len > size) {
    throw std::runtime_error("Truncated .npy header dictionary in " + label);
  }

  const std::string header(reinterpret_cast<const char *>(bytes + header_offset), header_len);
  std::smatch m;
  if (std::regex_search(header, m, std::regex(R"('fortran_order'\s*:\s*(True|False))")) && m[1] == "True") {
    throw std::runtime_error("Fortran-order .npy arrays are not supported in " + label);
  }
  if (!std::regex_search(header, m, std::regex(R"('descr'\s*:\s*'([^']+)')"))) {
    throw std::runtime_error("Missing descr in .npy header: " + label);
  }
  const std::string descr = m[1].str();

  if (!std::regex_search(header, m, std::regex(R"('shape'\s*:\s*\(([^)]*)\))"))) {
    throw std::runtime_error("Missing shape in .npy header: " + label);
  }
  const std::string shape_str = m[1].str();
  std::vector<int> shape;
  std::regex int_re(R"(\d+)");
  for (auto it = std::sregex_iterator(shape_str.begin(), shape_str.end(), int_re);
    it != std::sregex_iterator(); ++it)
  {
    shape.push_back(std::stoi(it->str()));
  }

  std::size_t count = 1;
  for (int dim : shape) {
    if (dim <= 0) {
      throw std::runtime_error("Non-positive shape dimension in " + label);
    }
    count *= static_cast<std::size_t>(dim);
  }

  const uint8_t * payload = bytes + header_offset + header_len;
  const std::size_t payload_bytes = size - (header_offset + header_len);

  NpyArray arr;
  arr.shape = std::move(shape);
  arr.descr = descr;
  arr.values.resize(count, 0.0);

  if (descr == "<f8" || descr == "=f8") {
    if (payload_bytes < count * sizeof(double)) {
      throw std::runtime_error("Truncated float64 .npy payload in " + label);
    }
    std::memcpy(arr.values.data(), payload, count * sizeof(double));
  } else if (descr == "<f4" || descr == "=f4") {
    if (payload_bytes < count * sizeof(float)) {
      throw std::runtime_error("Truncated float32 .npy payload in " + label);
    }
    for (std::size_t i = 0; i < count; ++i) {
      float v = 0.0F;
      std::memcpy(&v, payload + i * sizeof(float), sizeof(float));
      arr.values[i] = static_cast<double>(v);
    }
  } else if (descr == "|b1" || descr == "|u1" || descr == "<u1") {
    if (payload_bytes < count) {
      throw std::runtime_error("Truncated byte/bool .npy payload in " + label);
    }
    for (std::size_t i = 0; i < count; ++i) {
      arr.values[i] = payload[i] != 0 ? 1.0 : 0.0;
    }
  } else if (descr == "<i8" || descr == "=i8") {
    if (payload_bytes < count * sizeof(int64_t)) {
      throw std::runtime_error("Truncated int64 .npy payload in " + label);
    }
    for (std::size_t i = 0; i < count; ++i) {
      int64_t v = 0;
      std::memcpy(&v, payload + i * sizeof(int64_t), sizeof(int64_t));
      arr.values[i] = static_cast<double>(v);
    }
  } else {
    throw std::runtime_error("Unsupported .npy dtype '" + descr + "' in " + label);
  }

  return arr;
}

std::vector<uint8_t> readAllBytes(const std::filesystem::path & path)
{
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    throw std::runtime_error("Cannot open flow file: " + path.string());
  }
  const auto end_pos = ifs.tellg();
  if (end_pos < 0) {
    throw std::runtime_error("Failed reading size of flow file: " + path.string());
  }
  std::vector<uint8_t> buf(static_cast<std::size_t>(end_pos));
  ifs.seekg(0, std::ios::beg);
  if (!buf.empty() && !ifs.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(buf.size()))) {
    throw std::runtime_error("Failed reading flow file: " + path.string());
  }
  return buf;
}

std::vector<std::pair<std::string, std::vector<uint8_t>>> readZipEntries(
  const std::vector<uint8_t> & archive,
  const std::string & label)
{
  if (archive.size() < 22) {
    throw std::runtime_error("Invalid .npz archive (too small): " + label);
  }
  const std::size_t max_comment = std::min<std::size_t>(archive.size(), 65557);
  std::size_t eocd_pos = std::numeric_limits<std::size_t>::max();
  for (std::size_t back = 22; back <= max_comment; ++back) {
    const std::size_t pos = archive.size() - back;
    if (readLE32(archive.data() + pos) == 0x06054b50U) {
      eocd_pos = pos;
      break;
    }
  }
  if (eocd_pos == std::numeric_limits<std::size_t>::max()) {
    throw std::runtime_error("Cannot locate ZIP central directory in .npz: " + label);
  }

  const uint16_t num_entries = readLE16(archive.data() + eocd_pos + 10);
  const uint32_t cd_size = readLE32(archive.data() + eocd_pos + 12);
  const uint32_t cd_offset = readLE32(archive.data() + eocd_pos + 16);
  if (static_cast<std::size_t>(cd_offset) + static_cast<std::size_t>(cd_size) > archive.size()) {
    throw std::runtime_error("Corrupt central directory bounds in .npz: " + label);
  }

  std::vector<std::pair<std::string, std::vector<uint8_t>>> entries;
  std::size_t cursor = cd_offset;
  for (uint16_t idx = 0; idx < num_entries; ++idx) {
    if (cursor + 46 > archive.size() || readLE32(archive.data() + cursor) != 0x02014b50U) {
      throw std::runtime_error("Corrupt central directory header in .npz: " + label);
    }
    const uint16_t method = readLE16(archive.data() + cursor + 10);
    const uint32_t comp_size = readLE32(archive.data() + cursor + 20);
    const uint32_t uncomp_size = readLE32(archive.data() + cursor + 24);
    const uint16_t name_len = readLE16(archive.data() + cursor + 28);
    const uint16_t extra_len = readLE16(archive.data() + cursor + 30);
    const uint16_t comment_len = readLE16(archive.data() + cursor + 32);
    const uint32_t local_offset = readLE32(archive.data() + cursor + 42);

    if (cursor + 46 + name_len + extra_len + comment_len > archive.size()) {
      throw std::runtime_error("Truncated central directory entry in .npz: " + label);
    }
    std::string entry_name(reinterpret_cast<const char *>(archive.data() + cursor + 46), name_len);
    cursor += 46 + name_len + extra_len + comment_len;

    if (static_cast<std::size_t>(local_offset) + 30 > archive.size() ||
      readLE32(archive.data() + local_offset) != 0x04034b50U)
    {
      throw std::runtime_error("Corrupt local file header in .npz: " + label);
    }
    const uint16_t lf_name_len = readLE16(archive.data() + local_offset + 26);
    const uint16_t lf_extra_len = readLE16(archive.data() + local_offset + 28);
    const std::size_t data_offset = static_cast<std::size_t>(local_offset) + 30 + lf_name_len + lf_extra_len;
    if (data_offset + comp_size > archive.size()) {
      throw std::runtime_error("Truncated entry payload in .npz: " + entry_name);
    }

    std::vector<uint8_t> out(uncomp_size);
    if (method == 0) {
      if (comp_size != uncomp_size) {
        throw std::runtime_error("Mismatched stored size in .npz entry: " + entry_name);
      }
      if (uncomp_size > 0) {
        std::memcpy(out.data(), archive.data() + data_offset, uncomp_size);
      }
    } else if (method == 8) {
      z_stream strm{};
      strm.next_in = const_cast<Bytef *>(reinterpret_cast<const Bytef *>(archive.data() + data_offset));
      strm.avail_in = comp_size;
      strm.next_out = reinterpret_cast<Bytef *>(out.data());
      strm.avail_out = uncomp_size;
      if (inflateInit2(&strm, -MAX_WBITS) != Z_OK) {
        throw std::runtime_error("zlib inflateInit2 failed for .npz entry: " + entry_name);
      }
      const int ret = inflate(&strm, Z_FINISH);
      inflateEnd(&strm);
      if (ret != Z_STREAM_END) {
        throw std::runtime_error("zlib decompression failed for .npz entry: " + entry_name);
      }
    } else {
      throw std::runtime_error("Unsupported ZIP compression method in .npz entry: " + entry_name);
    }
    entries.emplace_back(std::move(entry_name), std::move(out));
  }
  return entries;
}

struct SidecarMeta
{
  bool found{false};
  double origin_x{0.0};
  double origin_y{0.0};
  double resolution{0.5};
  double t_base{-1.0};
  double duration{-1.0};
  bool already_people_bins{false};
  bool frame_is_global{false};
  bool has_authored_map_origin{false};
  double authored_map_origin_x{0.0};
  double authored_map_origin_y{0.0};
};

SidecarMeta parseMetaNode(const YAML::Node & root)
{
  SidecarMeta meta;
  meta.found = true;
  if (root["grid"] && root["grid"].IsMap()) {
    const auto g = root["grid"];
    if (g["x0"]) {
      meta.origin_x = g["x0"].as<double>();
    }
    if (g["y0"]) {
      meta.origin_y = g["y0"].as<double>();
    }
    if (g["cell"]) {
      meta.resolution = g["cell"].as<double>();
    } else if (g["resolution"]) {
      meta.resolution = g["resolution"].as<double>();
    }
  }
  if (root["origin_x"]) {
    meta.origin_x = root["origin_x"].as<double>();
  } else if (root["x0"]) {
    meta.origin_x = root["x0"].as<double>();
  }
  if (root["origin_y"]) {
    meta.origin_y = root["origin_y"].as<double>();
  } else if (root["y0"]) {
    meta.origin_y = root["y0"].as<double>();
  }
  if (root["resolution"]) {
    meta.resolution = root["resolution"].as<double>();
  } else if (root["cell"]) {
    meta.resolution = root["cell"].as<double>();
  }
  if (root["T_base"]) {
    meta.t_base = root["T_base"].as<double>();
  } else if (root["t_base"]) {
    meta.t_base = root["t_base"].as<double>();
  }
  if (root["duration"]) {
    meta.duration = root["duration"].as<double>();
  }
  if (root["already_people_bins"]) {
    meta.already_people_bins = root["already_people_bins"].as<bool>();
  }
  if (root["frame_is_global"]) {
    meta.frame_is_global = root["frame_is_global"].as<bool>();
  }
  if (root["authored_map_origin"] && root["authored_map_origin"].IsSequence() && root["authored_map_origin"].size() >= 2) {
    meta.has_authored_map_origin = true;
    meta.authored_map_origin_x = root["authored_map_origin"][0].as<double>();
    meta.authored_map_origin_y = root["authored_map_origin"][1].as<double>();
  } else if (root["root"] && root["root"].IsScalar()) {
    namespace fs = std::filesystem;
    const fs::path map_yaml = fs::path(root["root"].as<std::string>()) / "map" / "0.yaml";
    if (fs::exists(map_yaml)) {
      const YAML::Node mdoc = YAML::LoadFile(map_yaml.string());
      if (mdoc["origin"] && mdoc["origin"].IsSequence() && mdoc["origin"].size() >= 2) {
        meta.has_authored_map_origin = true;
        meta.authored_map_origin_x = mdoc["origin"][0].as<double>();
        meta.authored_map_origin_y = mdoc["origin"][1].as<double>();
      }
    }
  }
  return meta;
}

void flattenYamlNumbers(const YAML::Node & node, std::vector<double> & out)
{
  if (node.IsSequence()) {
    for (const auto & child : node) {
      flattenYamlNumbers(child, out);
    }
  } else if (node.IsScalar()) {
    const std::string s = node.as<std::string>();
    if (s == "true" || s == "True") {
      out.push_back(1.0);
    } else if (s == "false" || s == "False") {
      out.push_back(0.0);
    } else {
      out.push_back(node.as<double>());
    }
  }
}

bool isTraversableCell(unsigned char c, const FlowParams & params) noexcept
{
  if (c == 255U) {
    return params.allow_unknown;
  }
  return static_cast<int>(c) < params.lethal_cost_threshold;
}

double cellBaseFactor(unsigned char c, const FlowParams & params) noexcept
{
  const double eff = (c == 255U) ? params.unknown_cost : static_cast<double>(c);
  return 1.0 + params.costmap_weight * eff;
}

bool snapToTraversable(
  const unsigned char * costmap,
  int size_x,
  int size_y,
  double resolution,
  int & mx,
  int & my,
  const FlowParams & params,
  const std::vector<uint8_t> * allowed_mask = nullptr) noexcept
{
  const auto valid = [&](int x, int y) {
      if (x < 0 || x >= size_x || y < 0 || y >= size_y) {
        return false;
      }
      const std::size_t idx = static_cast<std::size_t>(y) * static_cast<std::size_t>(size_x) + static_cast<std::size_t>(x);
      if (allowed_mask != nullptr && (*allowed_mask)[idx] == 0U) {
        return false;
      }
      return isTraversableCell(costmap[idx], params);
    };
  if (valid(mx, my)) {
    return true;
  }
  if (params.tolerance <= 0.0 || resolution <= 0.0) {
    return false;
  }
  const int max_r = static_cast<int>(std::ceil(params.tolerance / resolution));
  const double tol_sq = (params.tolerance / resolution) * (params.tolerance / resolution);
  double best_d2 = std::numeric_limits<double>::infinity();
  int best_x = -1;
  int best_y = -1;
  for (int dy = -max_r; dy <= max_r; ++dy) {
    for (int dx = -max_r; dx <= max_r; ++dx) {
      const double d2 = static_cast<double>(dx * dx + dy * dy);
      if (d2 > tol_sq || d2 >= best_d2) {
        continue;
      }
      const int nx = mx + dx;
      const int ny = my + dy;
      if (valid(nx, ny)) {
        best_d2 = d2;
        best_x = nx;
        best_y = ny;
      }
    }
  }
  if (best_x >= 0) {
    mx = best_x;
    my = best_y;
    return true;
  }
  return false;
}

}  // namespace

std::array<double, kHeadingBins> binCenters() noexcept
{
  std::array<double, kHeadingBins> out{};
  for (int b = 0; b < kHeadingBins; ++b) {
    out[b] = -kPi + (static_cast<double>(b) + 0.5) * 2.0 * kPi / static_cast<double>(kHeadingBins);
  }
  return out;
}

std::vector<double> computePeopleBins(
  const std::vector<double> & raw_bins,
  int ny,
  int nx,
  double t_base,
  double duration)
{
  const std::size_t n_cells = static_cast<std::size_t>(ny) * static_cast<std::size_t>(nx);
  if (ny <= 0 || nx <= 0 || raw_bins.size() != n_cells * kTotalBins) {
    throw std::invalid_argument("computePeopleBins: raw_bins size does not match (ny, nx, 9)");
  }
  if (duration <= 0.0) {
    throw std::invalid_argument("computePeopleBins: duration must be positive");
  }

  std::vector<double> cell_sum(n_cells, 0.0);
  double total_sum = 0.0;
  for (std::size_t c = 0; c < n_cells; ++c) {
    double s = 0.0;
    const double * row = raw_bins.data() + c * kTotalBins;
    for (int b = 0; b < kTotalBins; ++b) {
      s += std::max(0.0, row[b]);
    }
    cell_sum[c] = s;
    total_sum += s;
  }

  std::vector<double> pb(n_cells * kTotalBins, 0.0);
  if (total_sum <= 0.0 || t_base <= 0.0) {
    return pb;
  }

  for (std::size_t c = 0; c < n_cells; ++c) {
    const double cs = cell_sum[c];
    if (cs <= 0.0) {
      continue;
    }
    const double q = cs / total_sum;
    const double p = std::min(1.0, t_base * q / duration);
    const double scale = p / cs;
    const double * src = raw_bins.data() + c * kTotalBins;
    double * dst = pb.data() + c * kTotalBins;
    for (int b = 0; b < kTotalBins; ++b) {
      dst[b] = std::max(0.0, src[b]) * scale;
    }
  }
  return pb;
}

double computeEdgeWeight(
  double length_m,
  double theta_rad,
  const double * pb_u,
  const double * pb_v,
  double base_u,
  double base_v,
  const FlowParams & params,
  EdgeLambdas * out_lambdas) noexcept
{
  const auto centres = binCenters();
  double co_u = 0.0;
  double opp_u = 0.0;
  double co_v = 0.0;
  double opp_v = 0.0;

  for (int b = 0; b < kHeadingBins; ++b) {
    const double cosd = std::cos(centres[b] - theta_rad);
    const double w_co = 0.5 * (1.0 + cosd);
    const double w_opp = 0.5 * (1.0 - cosd);
    co_u += pb_u[b] * w_co;
    opp_u += pb_u[b] * w_opp;
    co_v += pb_v[b] * w_co;
    opp_v += pb_v[b] * w_opp;
  }
  const double st_u = pb_u[kStandingBin];
  const double st_v = pb_v[kStandingBin];

  const double a_par = params.effectiveAlphaParallel();
  const double a_opp = params.effectiveAlphaOpposing();
  const double a_std = params.effectiveAlphaStanding();

  double sur_u = a_par * co_u + a_opp * opp_u + a_std * st_u;
  double sur_v = a_par * co_v + a_opp * opp_v + a_std * st_v;
  if (params.surcharge_cap_per_m > 0.0) {
    sur_u = std::min(sur_u, params.surcharge_cap_per_m);
    sur_v = std::min(sur_v, params.surcharge_cap_per_m);
  }

  if (out_lambdas != nullptr) {
    out_lambdas->co = length_m * 0.5 * (co_u + co_v);
    out_lambdas->opp = length_m * 0.5 * (opp_u + opp_v);
    out_lambdas->stand = length_m * 0.5 * (st_u + st_v);
  }
  return length_m * 0.5 * (base_u + base_v) + length_m * 0.5 * (sur_u + sur_v);
}

const double * FlowGrid::sampleLocal(double lx, double ly) const noexcept
{
  if (empty() || resolution <= 0.0) {
    return kZeroBins.data();
  }
  const int fi = static_cast<int>(std::floor((ly - origin_y) / resolution));
  const int fj = static_cast<int>(std::floor((lx - origin_x) / resolution));
  if (fi < 0 || fi >= ny || fj < 0 || fj >= nx) {
    return kZeroBins.data();
  }
  const std::size_t cell_idx = static_cast<std::size_t>(fi) * static_cast<std::size_t>(nx) + static_cast<std::size_t>(fj);
  if (!room_mask.empty() && room_mask[cell_idx] == 0U) {
    return kZeroBins.data();
  }
  return pb.data() + cell_idx * kTotalBins;
}

FlowGrid FlowGrid::fromFloat32MultiArray(const std_msgs::msg::Float32MultiArray & msg)
{
  FlowGrid grid;
  const bool is_v1 = msg.data.size() >= kWireHeaderFloats && std::abs(msg.data[0] - kWireMagic) < 0.5F;
  const bool is_v2 = msg.data.size() >= kWireHeaderFloatsV2 && std::abs(msg.data[0] - kWireMagicV2) < 0.5F;
  if (is_v1 || is_v2) {
    const std::size_t hdr_len = is_v2 ? kWireHeaderFloatsV2 : kWireHeaderFloats;
    grid.origin_x = static_cast<double>(msg.data[1]);
    grid.origin_y = static_cast<double>(msg.data[2]);
    grid.resolution = static_cast<double>(msg.data[3]);
    grid.ny = static_cast<int>(std::lround(msg.data[4]));
    grid.nx = static_cast<int>(std::lround(msg.data[5]));
    const double t_base = static_cast<double>(msg.data[6]);
    const double duration = static_cast<double>(msg.data[7]);
    if (is_v2) {
      const int flags = static_cast<int>(std::lround(msg.data[8]));
      grid.frame_is_global = (flags & 1) != 0;
      grid.has_authored_map_origin = (flags & 2) != 0;
      grid.authored_map_origin_x = static_cast<double>(msg.data[9]);
      grid.authored_map_origin_y = static_cast<double>(msg.data[10]);
    }

    if (grid.ny <= 0 || grid.nx <= 0 || grid.resolution <= 0.0) {
      throw std::runtime_error("Invalid dimensions/resolution in FlowGrid message header");
    }
    const std::size_t n_cells = static_cast<std::size_t>(grid.ny) * static_cast<std::size_t>(grid.nx);
    const std::size_t bins_len = n_cells * kTotalBins;
    if (msg.data.size() != hdr_len + bins_len &&
      msg.data.size() != hdr_len + bins_len + n_cells)
    {
      throw std::runtime_error("Unexpected payload length in FlowGrid Float32MultiArray message");
    }

    std::vector<double> raw(bins_len, 0.0);
    for (std::size_t i = 0; i < bins_len; ++i) {
      raw[i] = static_cast<double>(msg.data[hdr_len + i]);
    }
    if (t_base > 0.0 && duration > 0.0) {
      grid.pb = computePeopleBins(raw, grid.ny, grid.nx, t_base, duration);
    } else {
      grid.pb = std::move(raw);
    }

    if (msg.data.size() == hdr_len + bins_len + n_cells) {
      grid.room_mask.resize(n_cells, 0U);
      const std::size_t mask_offset = hdr_len + bins_len;
      for (std::size_t i = 0; i < n_cells; ++i) {
        grid.room_mask[i] = msg.data[mask_offset + i] > 0.5F ? 1U : 0U;
      }
    }
    return grid;
  }

  if (msg.layout.dim.size() == 3 && msg.layout.dim[2].size == static_cast<uint32_t>(kTotalBins)) {
    grid.ny = static_cast<int>(msg.layout.dim[0].size);
    grid.nx = static_cast<int>(msg.layout.dim[1].size);
    const std::size_t bins_len = static_cast<std::size_t>(grid.ny) * static_cast<std::size_t>(grid.nx) * kTotalBins;
    if (msg.data.size() != bins_len) {
      throw std::runtime_error("Float32MultiArray data size does not match 3D layout dimensions");
    }
    grid.pb.resize(bins_len);
    for (std::size_t i = 0; i < bins_len; ++i) {
      grid.pb[i] = static_cast<double>(msg.data[i]);
    }
    return grid;
  }

  throw std::runtime_error("Unsupported Float32MultiArray format for FlowGrid");
}

std_msgs::msg::Float32MultiArray FlowGrid::toFloat32MultiArray() const
{
  std_msgs::msg::Float32MultiArray msg;
  if (empty()) {
    return msg;
  }
  const std::size_t n_cells = static_cast<std::size_t>(ny) * static_cast<std::size_t>(nx);
  const std::size_t bins_len = n_cells * kTotalBins;
  const bool has_mask = (room_mask.size() == n_cells);
  const bool use_v2 = frame_is_global || has_authored_map_origin;
  const std::size_t hdr_len = use_v2 ? kWireHeaderFloatsV2 : kWireHeaderFloats;

  msg.data.resize(hdr_len + bins_len + (has_mask ? n_cells : 0U));
  msg.data[0] = use_v2 ? kWireMagicV2 : kWireMagic;
  msg.data[1] = static_cast<float>(origin_x);
  msg.data[2] = static_cast<float>(origin_y);
  msg.data[3] = static_cast<float>(resolution);
  msg.data[4] = static_cast<float>(ny);
  msg.data[5] = static_cast<float>(nx);
  msg.data[6] = -1.0F;
  msg.data[7] = -1.0F;
  if (use_v2) {
    const int flags = (frame_is_global ? 1 : 0) | (has_authored_map_origin ? 2 : 0);
    msg.data[8] = static_cast<float>(flags);
    msg.data[9] = static_cast<float>(authored_map_origin_x);
    msg.data[10] = static_cast<float>(authored_map_origin_y);
  }
  for (std::size_t i = 0; i < bins_len; ++i) {
    msg.data[hdr_len + i] = static_cast<float>(pb[i]);
  }
  if (has_mask) {
    for (std::size_t i = 0; i < n_cells; ++i) {
      msg.data[hdr_len + bins_len + i] = room_mask[i] != 0U ? 1.0F : 0.0F;
    }
  }
  return msg;
}

FlowGrid FlowGrid::loadFromFile(
  const std::string & path,
  const std::string & flow_key,
  double override_t_base,
  double override_duration)
{
  namespace fs = std::filesystem;
  const fs::path fpath(path);
  if (!fs::exists(fpath)) {
    throw std::runtime_error("Flow map file does not exist: " + path);
  }

  const std::string ext = fpath.extension().string();
  SidecarMeta meta;
  const fs::path sidecar = fpath.parent_path() / (fpath.stem().string() + ".json");
  if (ext != ".json" && ext != ".yaml" && ext != ".yml" && fs::exists(sidecar)) {
    meta = parseMetaNode(YAML::LoadFile(sidecar.string()));
  }
  if (!meta.has_authored_map_origin) {
    const fs::path local_map_yaml = fpath.parent_path() / "map" / "0.yaml";
    if (fs::exists(local_map_yaml)) {
      const YAML::Node mdoc = YAML::LoadFile(local_map_yaml.string());
      if (mdoc["origin"] && mdoc["origin"].IsSequence() && mdoc["origin"].size() >= 2) {
        meta.has_authored_map_origin = true;
        meta.authored_map_origin_x = mdoc["origin"][0].as<double>();
        meta.authored_map_origin_y = mdoc["origin"][1].as<double>();
      }
    }
  }

  const auto finalizeGrid = [&](
    const std::vector<double> & raw_values,
    int ny,
    int nx,
    const std::vector<uint8_t> & mask) -> FlowGrid
    {
      FlowGrid g;
      g.origin_x = meta.origin_x;
      g.origin_y = meta.origin_y;
      g.resolution = meta.resolution > 0.0 ? meta.resolution : 0.5;
      g.ny = ny;
      g.nx = nx;
      g.frame_is_global = meta.frame_is_global;
      g.has_authored_map_origin = meta.has_authored_map_origin;
      g.authored_map_origin_x = meta.authored_map_origin_x;
      g.authored_map_origin_y = meta.authored_map_origin_y;
      g.room_mask = mask;
      const double tb = override_t_base > 0.0 ? override_t_base : meta.t_base;
      const double dur = override_duration > 0.0 ? override_duration : meta.duration;
      if (!meta.already_people_bins && tb > 0.0 && dur > 0.0) {
        g.pb = computePeopleBins(raw_values, ny, nx, tb, dur);
      } else {
        g.pb = raw_values;
      }
      return g;
    };

  if (ext == ".json" || ext == ".yaml" || ext == ".yml") {
    const YAML::Node root = YAML::LoadFile(fpath.string());
    meta = parseMetaNode(root);
    if (root["data"]) {
      int ny = root["ny"] ? root["ny"].as<int>() : (root["grid"] && root["grid"]["ny"] ? root["grid"]["ny"].as<int>() : 0);
      int nx = root["nx"] ? root["nx"].as<int>() : (root["grid"] && root["grid"]["nx"] ? root["grid"]["nx"].as<int>() : 0);
      if ((ny <= 0 || nx <= 0) && root["data"].IsSequence() && root["data"].size() > 0 && root["data"][0].IsSequence()) {
        ny = static_cast<int>(root["data"].size());
        nx = static_cast<int>(root["data"][0].size());
      }
      std::vector<double> flat;
      flattenYamlNumbers(root["data"], flat);
      if (ny <= 0 || nx <= 0 || flat.size() != static_cast<std::size_t>(ny) * static_cast<std::size_t>(nx) * kTotalBins) {
        throw std::runtime_error("JSON/YAML flow grid 'data' size does not match (ny, nx, 9): " + path);
      }
      std::vector<uint8_t> mask;
      if (root["room_cells"]) {
        std::vector<double> raw_mask;
        flattenYamlNumbers(root["room_cells"], raw_mask);
        if (raw_mask.size() == static_cast<std::size_t>(ny) * static_cast<std::size_t>(nx)) {
          mask.resize(raw_mask.size());
          for (std::size_t i = 0; i < raw_mask.size(); ++i) {
            mask[i] = raw_mask[i] > 0.5 ? 1U : 0U;
          }
        }
      }
      return finalizeGrid(flat, ny, nx, mask);
    }

    const fs::path sibling_npz = fpath.parent_path() / (fpath.stem().string() + ".npz");
    if (fs::exists(sibling_npz)) {
      return loadFromFile(sibling_npz.string(), flow_key, override_t_base, override_duration);
    }
    const fs::path sibling_npy = fpath.parent_path() / (fpath.stem().string() + ".npy");
    if (fs::exists(sibling_npy)) {
      return loadFromFile(sibling_npy.string(), flow_key, override_t_base, override_duration);
    }
    throw std::runtime_error("Metadata JSON has neither inline 'data' nor sibling .npz/.npy: " + path);
  }

  if (ext == ".npy") {
    const auto bytes = readAllBytes(fpath);
    const auto arr = parseNpyBytes(bytes.data(), bytes.size(), path);
    if (arr.shape.size() != 3 || arr.shape[2] != kTotalBins) {
      throw std::runtime_error(".npy flow array must have shape (ny, nx, 9): " + path);
    }
    std::vector<uint8_t> mask;
    const fs::path room_npy = fpath.parent_path() / (fpath.stem().string() + ".room.npy");
    if (fs::exists(room_npy)) {
      const auto rbytes = readAllBytes(room_npy);
      const auto rarr = parseNpyBytes(rbytes.data(), rbytes.size(), room_npy.string());
      if (rarr.shape.size() == 2 && rarr.shape[0] == arr.shape[0] && rarr.shape[1] == arr.shape[1]) {
        mask.resize(rarr.values.size());
        for (std::size_t i = 0; i < rarr.values.size(); ++i) {
          mask[i] = rarr.values[i] > 0.5 ? 1U : 0U;
        }
      }
    }
    return finalizeGrid(arr.values, arr.shape[0], arr.shape[1], mask);
  }

  if (ext == ".npz") {
    const auto archive = readAllBytes(fpath);
    const auto entries = readZipEntries(archive, path);
    const std::vector<std::string> candidates = {
      flow_key + ".npy",
      "pb.npy",
      "p_hat.npy",
      "flow.npy",
      "p_old.npy"
    };

    const std::vector<uint8_t> * chosen_bytes = nullptr;
    std::string chosen_name;
    for (const auto & cand : candidates) {
      if (cand == ".npy") {
        continue;
      }
      for (const auto & kv : entries) {
        if (kv.first == cand) {
          chosen_bytes = &kv.second;
          chosen_name = kv.first;
          break;
        }
      }
      if (chosen_bytes != nullptr) {
        break;
      }
    }
    if (chosen_bytes == nullptr) {
      throw std::runtime_error("Requested flow key '" + flow_key + "' not found in .npz: " + path);
    }
    if (chosen_name == "pb.npy") {
      meta.already_people_bins = true;
    }

    const auto arr = parseNpyBytes(chosen_bytes->data(), chosen_bytes->size(), path + ":" + chosen_name);
    if (arr.shape.size() != 3 || arr.shape[2] != kTotalBins) {
      throw std::runtime_error(".npz entry '" + chosen_name + "' must have shape (ny, nx, 9)");
    }

    std::vector<uint8_t> mask;
    for (const auto & kv : entries) {
      if (kv.first == "room_cells.npy") {
        const auto rarr = parseNpyBytes(kv.second.data(), kv.second.size(), path + ":room_cells.npy");
        if (rarr.shape.size() == 2 && rarr.shape[0] == arr.shape[0] && rarr.shape[1] == arr.shape[1]) {
          mask.resize(rarr.values.size());
          for (std::size_t i = 0; i < rarr.values.size(); ++i) {
            mask[i] = rarr.values[i] > 0.5 ? 1U : 0U;
          }
        }
        break;
      }
    }
    return finalizeGrid(arr.values, arr.shape[0], arr.shape[1], mask);
  }

  throw std::runtime_error("Unsupported flow map file extension '" + ext + "' for " + path);
}

PlanResult planOnCostmap(
  const unsigned char * costmap,
  unsigned int size_x,
  unsigned int size_y,
  double resolution,
  double origin_x,
  double origin_y,
  int start_mx,
  int start_my,
  int goal_mx,
  int goal_my,
  const FlowGrid * flow_grid,
  const FlowParams & params,
  const std::function<bool()> & cancel_checker,
  const std::vector<uint8_t> * allowed_mask)
{
  PlanResult result;
  if (costmap == nullptr || size_x == 0U || size_y == 0U || resolution <= 0.0) {
    return result;
  }

  const int sx = static_cast<int>(size_x);
  const int sy = static_cast<int>(size_y);
  const std::size_t total_cells = static_cast<std::size_t>(sx) * static_cast<std::size_t>(sy);
  if (allowed_mask != nullptr && allowed_mask->size() != total_cells) {
    return result;
  }

  if (!snapToTraversable(costmap, sx, sy, resolution, start_mx, start_my, params, allowed_mask)) {
    return result;
  }
  if (!snapToTraversable(costmap, sx, sy, resolution, goal_mx, goal_my, params, allowed_mask)) {
    return result;
  }

  if (start_mx == goal_mx && start_my == goal_my) {
    result.success = true;
    result.cells.emplace_back(start_mx, start_my);
    return result;
  }

  const auto idx_of = [sx](int x, int y) noexcept -> std::size_t {
      return static_cast<std::size_t>(y) * static_cast<std::size_t>(sx) + static_cast<std::size_t>(x);
    };

  const std::size_t start_idx = idx_of(start_mx, start_my);
  const std::size_t goal_idx = idx_of(goal_mx, goal_my);

  struct CellState
  {
    double g{std::numeric_limits<double>::infinity()};
    int32_t parent{-1};
    uint32_t seen_gen{0U};
    uint32_t closed_gen{0U};
    int8_t parent_step{-1};
  };

  struct QueueNode
  {
    double f;
    std::size_t idx;
    bool operator>(const QueueNode & other) const noexcept
    {
      return f > other.f;
    }
  };

  struct SearchScratch
  {
    std::vector<CellState> cells;
    std::vector<QueueNode> heap_buf;
    uint32_t gen{0U};

    uint32_t prepare(std::size_t n)
    {
      if (cells.size() < n) {
        cells.assign(n, CellState{});
        gen = 0U;
      }
      heap_buf.clear();
      if (heap_buf.capacity() < (n >> 2U)) {
        heap_buf.reserve(n >> 2U);
      }
      ++gen;
      if (gen == 0U) {
        for (auto & c : cells) {
          c.seen_gen = 0U;
          c.closed_gen = 0U;
        }
        gen = 1U;
      }
      return gen;
    }
  };

  static std::mutex s_scratch_mutex;
  static std::vector<std::unique_ptr<SearchScratch>> s_scratch_pool;

  struct ScratchLease
  {
    std::unique_ptr<SearchScratch> ptr;
    ScratchLease()
    {
      std::lock_guard<std::mutex> lk(s_scratch_mutex);
      if (!s_scratch_pool.empty()) {
        ptr = std::move(s_scratch_pool.back());
        s_scratch_pool.pop_back();
      } else {
        ptr = std::make_unique<SearchScratch>();
      }
    }
    ~ScratchLease()
    {
      if (ptr) {
        std::lock_guard<std::mutex> lk(s_scratch_mutex);
        if (s_scratch_pool.size() < 8U) {
          s_scratch_pool.push_back(std::move(ptr));
        }
      }
    }
    ScratchLease(const ScratchLease &) = delete;
    ScratchLease & operator=(const ScratchLease &) = delete;
  } lease;

  const uint32_t cur_gen = lease.ptr->prepare(total_cells);
  CellState * const cells = lease.ptr->cells.data();
  auto & heap = lease.ptr->heap_buf;
  const std::greater<QueueNode> heap_cmp{};

  const auto heap_push = [&](double f, std::size_t idx) {
      heap.push_back(QueueNode{f, idx});
      std::push_heap(heap.begin(), heap.end(), heap_cmp);
    };
  const auto heap_pop = [&]() noexcept -> QueueNode {
      std::pop_heap(heap.begin(), heap.end(), heap_cmp);
      const QueueNode top = heap.back();
      heap.pop_back();
      return top;
    };

  const auto heuristic = [&](int x, int y) noexcept -> double {
      const double dx = static_cast<double>(x - goal_mx);
      const double dy = static_cast<double>(y - goal_my);
      return resolution * std::sqrt(dx * dx + dy * dy);
    };

  cells[start_idx] = CellState{0.0, -1, cur_gen, 0U, -1};
  heap_push(heuristic(start_mx, start_my), start_idx);

  const auto & steps = precomputedSteps();
  const bool use_flow = (flow_grid != nullptr && !flow_grid->empty() && flow_grid->resolution > 0.0);
  const double a_par = params.effectiveAlphaParallel();
  const double a_opp = params.effectiveAlphaOpposing();
  const double a_std = params.effectiveAlphaStanding();
  const double cap = params.surcharge_cap_per_m;
  const double env_off_x = params.env_offset_x;
  const double env_off_y = params.env_offset_y;

  std::array<double, 256> base_lut{};
  std::array<uint8_t, 256> trav_lut{};
  for (int c = 0; c < 256; ++c) {
    const auto uc = static_cast<unsigned char>(c);
    base_lut[static_cast<std::size_t>(c)] = cellBaseFactor(uc, params);
    trav_lut[static_cast<std::size_t>(c)] = isTraversableCell(uc, params) ? 1U : 0U;
  }

  std::size_t zero_flow_slot = 0U;
  std::vector<double> flow_sur;
  std::vector<int32_t> col_fj;
  std::vector<int32_t> row_fi;
  int flow_nx = 0;
  bool has_room_mask = false;
  if (use_flow) {
    flow_nx = flow_grid->nx;
    const int flow_ny = flow_grid->ny;
    const std::size_t n_flow = static_cast<std::size_t>(flow_nx) * static_cast<std::size_t>(flow_ny);
    zero_flow_slot = n_flow;
    has_room_mask = !flow_grid->room_mask.empty();
    flow_sur.assign((n_flow + 1U) * 8U, 0.0);
    for (std::size_t fc = 0U; fc < n_flow; ++fc) {
      if (has_room_mask && flow_grid->room_mask[fc] == 0U) {
        continue;
      }
      const double * pbc = flow_grid->pb.data() + fc * kTotalBins;
      const double st_term = a_std * pbc[kStandingBin];
      for (int s = 0; s < 8; ++s) {
        double co = 0.0;
        double opp = 0.0;
        for (int b = 0; b < kHeadingBins; ++b) {
          co += pbc[b] * steps[s].w_co[b];
          opp += pbc[b] * steps[s].w_opp[b];
        }
        double sur = a_par * co + a_opp * opp + st_term;
        if (cap > 0.0) {
          sur = std::min(sur, cap);
        }
        flow_sur[fc * 8U + static_cast<std::size_t>(s)] = sur;
      }
    }
    col_fj.resize(static_cast<std::size_t>(sx));
    for (int x = 0; x < sx; ++x) {
      const double lx = origin_x + (static_cast<double>(x) + 0.5) * resolution - env_off_x;
      const int fj = static_cast<int>(std::floor((lx - flow_grid->origin_x) / flow_grid->resolution));
      col_fj[static_cast<std::size_t>(x)] = (fj >= 0 && fj < flow_nx) ? fj : -1;
    }
    row_fi.resize(static_cast<std::size_t>(sy));
    for (int y = 0; y < sy; ++y) {
      const double ly = origin_y + (static_cast<double>(y) + 0.5) * resolution - env_off_y;
      const int fi = static_cast<int>(std::floor((ly - flow_grid->origin_y) / flow_grid->resolution));
      row_fi[static_cast<std::size_t>(y)] = (fi >= 0 && fi < flow_ny) ? fi : -1;
    }
  }
  const auto flow_slot_of = [&](int x, int y) noexcept -> std::size_t {
      const int fi = row_fi[static_cast<std::size_t>(y)];
      const int fj = col_fj[static_cast<std::size_t>(x)];
      if (fi < 0 || fj < 0) {
        return zero_flow_slot;
      }
      return static_cast<std::size_t>(fi) * static_cast<std::size_t>(flow_nx) + static_cast<std::size_t>(fj);
    };

  const double tol_cells_sq = (params.tolerance > 0.0) ?
    (params.tolerance / resolution) * (params.tolerance / resolution) : -1.0;
  double best_fallback_d2 = std::numeric_limits<double>::infinity();
  std::size_t best_fallback_idx = total_cells;

  std::size_t reached_idx = total_cells;

  std::array<std::ptrdiff_t, 8> step_off{};
  for (int s = 0; s < 8; ++s) {
    step_off[static_cast<std::size_t>(s)] =
      static_cast<std::ptrdiff_t>(steps[s].dr) * static_cast<std::ptrdiff_t>(sx) +
      static_cast<std::ptrdiff_t>(steps[s].dc);
  }

  while (!heap.empty()) {
    const QueueNode top = heap_pop();

    CellState & u_cell = cells[top.idx];
    if (u_cell.closed_gen == cur_gen) {
      continue;
    }
    u_cell.closed_gen = cur_gen;
    ++result.expansions;

    if ((result.expansions & 0xFFFU) == 0U && cancel_checker && cancel_checker()) {
      return PlanResult{};
    }

    if (top.idx == goal_idx) {
      reached_idx = goal_idx;
      break;
    }

    const int ux = static_cast<int>(top.idx % static_cast<std::size_t>(sx));
    const int uy = static_cast<int>(top.idx / static_cast<std::size_t>(sx));

    if (tol_cells_sq >= 0.0) {
      const double dx = static_cast<double>(ux - goal_mx);
      const double dy = static_cast<double>(uy - goal_my);
      const double d2 = dx * dx + dy * dy;
      if (d2 <= tol_cells_sq && d2 < best_fallback_d2) {
        best_fallback_d2 = d2;
        best_fallback_idx = top.idx;
      }
    }

    const double base_u = base_lut[costmap[top.idx]];
    const std::size_t fslot_u = use_flow ? (flow_slot_of(ux, uy) * 8U) : 0U;
    const double gu = u_cell.g;

    for (int s = 0; s < 8; ++s) {
      const int vx = ux + steps[s].dc;
      const int vy = uy + steps[s].dr;
      if (vx < 0 || vx >= sx || vy < 0 || vy >= sy) {
        continue;
      }
      const std::size_t v_idx = static_cast<std::size_t>(
        static_cast<std::ptrdiff_t>(top.idx) + step_off[static_cast<std::size_t>(s)]);
      if (trav_lut[costmap[v_idx]] == 0U) {
        continue;
      }
      if (allowed_mask != nullptr && (*allowed_mask)[v_idx] == 0U) {
        continue;
      }
      CellState & v_cell = cells[v_idx];
      if (v_cell.closed_gen == cur_gen) {
        continue;
      }
      if (params.prevent_corner_cutting && steps[s].dc != 0 && steps[s].dr != 0) {
        const auto u_off = static_cast<std::ptrdiff_t>(top.idx);
        const auto c1 = static_cast<std::size_t>(u_off + static_cast<std::ptrdiff_t>(steps[s].dc));
        const auto c2 = static_cast<std::size_t>(
          u_off + static_cast<std::ptrdiff_t>(steps[s].dr) * static_cast<std::ptrdiff_t>(sx));
        if (trav_lut[costmap[c1]] == 0U || trav_lut[costmap[c2]] == 0U) {
          continue;
        }
      }

      const double edge_len = steps[s].unit_len * resolution;
      const double base_v = base_lut[costmap[v_idx]];
      double edge_cost = edge_len * 0.5 * (base_u + base_v);

      if (use_flow) {
        const double sur_u = flow_sur[fslot_u + static_cast<std::size_t>(s)];
        const double sur_v = flow_sur[flow_slot_of(vx, vy) * 8U + static_cast<std::size_t>(s)];
        edge_cost += edge_len * 0.5 * (sur_u + sur_v);
      }

      const double tentative_g = gu + edge_cost;
      if (v_cell.seen_gen != cur_gen || tentative_g < v_cell.g) {
        v_cell.seen_gen = cur_gen;
        v_cell.g = tentative_g;
        v_cell.parent = static_cast<int32_t>(top.idx);
        v_cell.parent_step = static_cast<int8_t>(s);
        heap_push(tentative_g + heuristic(vx, vy), v_idx);
      }
    }
  }

  if (reached_idx == total_cells) {
    if (best_fallback_idx == total_cells) {
      return PlanResult{};
    }
    reached_idx = best_fallback_idx;
  }

  result.success = true;
  result.total_cost = cells[reached_idx].g;

  std::vector<std::size_t> rev_indices;
  for (std::size_t cur = reached_idx; ; ) {
    rev_indices.push_back(cur);
    if (cur == start_idx) {
      break;
    }
    const int32_t p = cells[cur].parent;
    if (p < 0) {
      return PlanResult{};
    }
    cur = static_cast<std::size_t>(p);
  }
  std::reverse(rev_indices.begin(), rev_indices.end());

  result.cells.reserve(rev_indices.size());
  for (std::size_t k = 0; k < rev_indices.size(); ++k) {
    const int cx = static_cast<int>(rev_indices[k] % static_cast<std::size_t>(sx));
    const int cy = static_cast<int>(rev_indices[k] / static_cast<std::size_t>(sx));
    result.cells.emplace_back(cx, cy);
    if (k > 0) {
      const int s = cells[rev_indices[k]].parent_step;
      const double edge_len = steps[s].unit_len * resolution;
      result.geometric_length += edge_len;
      if (use_flow) {
        const auto [px, py] = result.cells[k - 1];
        const double * pbu = flow_grid->sampleWorld(
          origin_x + (static_cast<double>(px) + 0.5) * resolution,
          origin_y + (static_cast<double>(py) + 0.5) * resolution,
          env_off_x, env_off_y);
        const double * pbv = flow_grid->sampleWorld(
          origin_x + (static_cast<double>(cx) + 0.5) * resolution,
          origin_y + (static_cast<double>(cy) + 0.5) * resolution,
          env_off_x, env_off_y);
        EdgeLambdas el{};
        computeEdgeWeight(
          edge_len, steps[s].theta, pbu, pbv,
          cellBaseFactor(costmap[rev_indices[k - 1]], params),
          cellBaseFactor(costmap[rev_indices[k]], params),
          params, &el);
        result.lambdas.co += el.co;
        result.lambdas.opp += el.opp;
        result.lambdas.stand += el.stand;
      }
    }
  }

  return result;
}

PlanResult planOnCostmapWithHysteresis(
  const unsigned char * costmap,
  unsigned int size_x,
  unsigned int size_y,
  double resolution,
  double origin_x,
  double origin_y,
  int start_mx,
  int start_my,
  int goal_mx,
  int goal_my,
  const FlowGrid * flow_grid,
  const FlowParams & params,
  const std::vector<std::pair<int, int>> & previous_cells,
  const std::function<bool()> & cancel_checker)
{
  PlanResult cand = planOnCostmap(
    costmap, size_x, size_y, resolution, origin_x, origin_y,
    start_mx, start_my, goal_mx, goal_my, flow_grid, params, cancel_checker);
  if (!cand.success || !params.enable_branch_hysteresis || previous_cells.size() < 2U || resolution <= 0.0) {
    return cand;
  }

  const auto [eff_sx, eff_sy] = cand.cells.front();
  std::size_t closest_k = 0U;
  double best_d2 = std::numeric_limits<double>::infinity();
  for (std::size_t k = 0U; k < previous_cells.size(); ++k) {
    const double dx = static_cast<double>(previous_cells[k].first - eff_sx);
    const double dy = static_cast<double>(previous_cells[k].second - eff_sy);
    const double d2 = dx * dx + dy * dy;
    if (d2 < best_d2) {
      best_d2 = d2;
      closest_k = k;
    }
  }

  const double tube_r_cells = std::max(1.0, params.corridor_tube_radius_m / resolution);
  if (best_d2 > tube_r_cells * tube_r_cells || closest_k + 1U >= previous_cells.size()) {
    return cand;
  }

  // Check max deviation of candidate path from the remaining forward suffix of previous_cells.
  double max_dev_d2 = 0.0;
  for (const auto & [cx, cy] : cand.cells) {
    double min_d2 = std::numeric_limits<double>::infinity();
    for (std::size_t k = closest_k; k < previous_cells.size(); ++k) {
      const double dx = static_cast<double>(previous_cells[k].first - cx);
      const double dy = static_cast<double>(previous_cells[k].second - cy);
      const double d2 = dx * dx + dy * dy;
      if (d2 < min_d2) {
        min_d2 = d2;
      }
    }
    if (min_d2 > max_dev_d2) {
      max_dev_d2 = min_d2;
    }
  }

  const double sep_cells = params.branch_separation_m / resolution;
  if (max_dev_d2 <= sep_cells * sep_cells) {
    return cand;  // Candidate remains inside the active corridor branch.
  }

  // Build homotopic corridor tube around forward suffix [closest_k .. end] + start/goal bridge.
  const int sx = static_cast<int>(size_x);
  const int sy = static_cast<int>(size_y);
  std::vector<uint8_t> tube_mask(static_cast<std::size_t>(sx) * static_cast<std::size_t>(sy), 0U);
  const int r_int = static_cast<int>(std::ceil(tube_r_cells));
  const double r2 = tube_r_cells * tube_r_cells;

  const auto stamp_disk = [&](int cx, int cy) {
      const int y0 = std::max(0, cy - r_int);
      const int y1 = std::min(sy - 1, cy + r_int);
      const int x0 = std::max(0, cx - r_int);
      const int x1 = std::min(sx - 1, cx + r_int);
      for (int y = y0; y <= y1; ++y) {
        const double dy2 = static_cast<double>((y - cy) * (y - cy));
        std::size_t row_off = static_cast<std::size_t>(y) * static_cast<std::size_t>(sx);
        for (int x = x0; x <= x1; ++x) {
          const double dx2 = static_cast<double>((x - cx) * (x - cx));
          if (dx2 + dy2 <= r2) {
            tube_mask[row_off + static_cast<std::size_t>(x)] = 1U;
          }
        }
      }
    };

  stamp_disk(eff_sx, eff_sy);
  stamp_disk(cand.cells.back().first, cand.cells.back().second);
  for (std::size_t k = closest_k; k < previous_cells.size(); ++k) {
    stamp_disk(previous_cells[k].first, previous_cells[k].second);
  }

  PlanResult cont = planOnCostmap(
    costmap, size_x, size_y, resolution, origin_x, origin_y,
    start_mx, start_my, goal_mx, goal_my, flow_grid, params, cancel_checker, &tube_mask);
  if (!cont.success) {
    return cand;  // Current branch blocked; switch immediately.
  }

  const std::size_t lookahead = std::max<std::size_t>(1U, static_cast<std::size_t>(std::lround(0.5 / resolution)));
  const auto & prev_pt = previous_cells[std::min(closest_k + lookahead, previous_cells.size() - 1U)];
  const auto & cand_pt = cand.cells[std::min(lookahead, cand.cells.size() - 1U)];
  const double fwd_x = static_cast<double>(prev_pt.first - previous_cells[closest_k].first);
  const double fwd_y = static_cast<double>(prev_pt.second - previous_cells[closest_k].second);
  const double init_x = static_cast<double>(cand_pt.first - cand.cells.front().first);
  const double init_y = static_cast<double>(cand_pt.second - cand.cells.front().second);
  const bool is_uturn = (fwd_x * init_x + fwd_y * init_y) < -1e-9;

  const double rel_term = (params.hysteresis_max_margin > 0.0) ?
    std::min(params.hysteresis_max_margin, params.hysteresis_rel_margin * cont.total_cost) :
    (params.hysteresis_rel_margin * cont.total_cost);
  const double margin =
    std::max(params.hysteresis_abs_margin, rel_term) +
    (is_uturn ? params.hysteresis_uturn_margin : 0.0);

  if (cand.total_cost + margin < cont.total_cost) {
    return cand;  // Genuine cost improvement (e.g. online k-track update) exceeds hysteresis.
  }

  cont.kept_previous_branch = true;
  return cont;
}

}  // namespace arena_cflow_planner
