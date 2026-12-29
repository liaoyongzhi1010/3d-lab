// CPU reference for pinhole Gaussian splatting with camera-Z and alpha outputs.
// The arrays passed by splat.py are row-major float32. No CUDA dependencies.
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
constexpr int side = 320, size = side * side, tile = 16;
constexpr float cutoff = 1.f / 255.f;

struct Projected {
    float x, y, z, xx, xy, yy, opacity, extent;
};

float dot(const float *a, const float *b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

// Columns of the rotated, scaled Gaussian, in world coordinates.
struct Frame {
    float columns[3][3];
    Frame(const float *q, const float *s) {
        const float inv = 1.f/std::sqrt(dot(q,q) + q[3]*q[3]);
        const float w=q[0]*inv, x=q[1]*inv, y=q[2]*inv, z=q[3]*inv;
        columns[0][0] = (1.f - 2.f*(y*y+z*z))*s[0];
        columns[0][1] = 2.f*(x*y+w*z)*s[0];
        columns[0][2] = 2.f*(x*z-w*y)*s[0];
        columns[1][0] = 2.f*(x*y-w*z)*s[1];
        columns[1][1] = (1.f - 2.f*(x*x+z*z))*s[1];
        columns[1][2] = 2.f*(y*z+w*x)*s[1];
        columns[2][0] = 2.f*(x*z+w*y)*s[2];
        columns[2][1] = 2.f*(y*z-w*x)*s[2];
        columns[2][2] = (1.f - 2.f*(x*x+y*y))*s[2];
    }
};

void project(std::vector<Projected>& list, const float *xyz, const Frame& frame,
             float opacity, const float *e, const float *k) {
    const float z = dot(e+8, xyz) + e[11];
    if (z <= .05f || z >= 10.f || opacity <= cutoff) return;
    const float x = dot(e, xyz) + e[3], y = dot(e+4, xyz) + e[7];
    const float fx = k[0], fy = k[4], cx = k[2], cy = k[5];
    const float u = fx*x/z + cx, v = fy*y/z + cy;
    const float tx = std::clamp(x/z, -(cx+.15f*side)/fx, (side-cx+.15f*side)/fx);
    const float ty = std::clamp(y/z, -(cy+.15f*side)/fy, (side-cy+.15f*side)/fy);
    // J * R_view * R_gaussian * diag(scale), then covariance in pixel units.
    float dx[3], dy[3];
    for (int j=0; j<3; ++j) {
        const float *c = frame.columns[j];
        const float dz = dot(e+8,c);
        dx[j] = (dot(e,c) - tx*dz)*(fx/z);
        dy[j] = (dot(e+4,c) - ty*dz)*(fy/z);
    }
    const float xx=dot(dx,dx)+.3f, yy=dot(dy,dy)+.3f, xy=dot(dx,dy);
    const float det=xx*yy - xy*xy;
    if (det <= 0.f) return;
    const float extent = std::sqrt(2.f*std::log(255.f*opacity));
    list.push_back({u,v,z,xx,xy,yy,opacity,extent});
}

// Tile culling is followed by an exact opacity test at pixel centers.
void composite(const Projected& p, float *zs, float *ts) {
    const float sx=std::sqrt(p.xx), sy=std::sqrt(p.yy);
    const float rx = std::ceil(std::min(p.extent,3.33f)*sx);
    const float ry = std::ceil(std::min(p.extent,3.33f)*sy);
    const int left = std::max(0, tile*int(std::floor((p.x-rx)/tile)));
    const int right = std::min(side, tile*int(std::ceil((p.x+rx)/tile)));
    const int top = std::max(0, tile*int(std::floor((p.y-ry)/tile)));
    const int bottom = std::min(side, tile*int(std::ceil((p.y+ry)/tile)));
    if (left >= right || top >= bottom) return;
    const float det=p.xx*p.yy - p.xy*p.xy;
    const float a=p.yy/det, b=-p.xy/det, c=p.xx/det;
    const int y0=std::max(top,int(std::floor(p.y-p.extent*sy))-1);
    const int y1=std::min(bottom,int(std::ceil(p.y+p.extent*sy))+1);
    for (int y=y0; y<y1; ++y) {
        const float dy=p.y-(y+.5f);
        const float center=p.x-p.xy*dy/p.yy;
        const float radius=std::sqrt(std::max(0.f,(p.extent*p.extent-dy*dy/p.yy)/a));
        const int x0=std::max(left,int(std::floor(center-radius))-1);
        const int x1=std::min(right,int(std::ceil(center+radius))+1);
        for (int x=x0; x<x1; ++x) {
            const int idx=y*side+x;
            if (ts[idx] < 0.f) continue;
            const float dx=p.x-(x+.5f);
            const float sigma=.5f*(a*dx*dx+c*dy*dy)+b*dx*dy;
            if (sigma < 0.f) continue;
            const float alpha=std::min(.999f,p.opacity*std::exp(-sigma));
            if (alpha < cutoff) continue;
            const float next = ts[idx]*(1.f-alpha);
            // A negative sign marks completed pixels while preserving T.
            if (next <= 1e-4f) {
                ts[idx] = -ts[idx];
                continue;
            }
            zs[idx] += p.z*(alpha*ts[idx]);
            ts[idx] = next;
        }
    }
}
}  // namespace

extern "C" void render_z_alpha(int n, int views,
        const float *xyz, const float *rotation, const float *scale, const float *opacity,
        const float *E, const float *K, float *depth, float *alpha) {
    std::vector<Frame> frames;
    frames.reserve(n);
    for (int i=0; i<n; ++i) frames.emplace_back(rotation+4*i,scale+3*i);
    std::vector<Projected> list;
    list.reserve(n);
    for (int v=0; v<views; ++v) {
        list.clear();
        for (int i=0; i<n; ++i) {
            project(list, xyz+3*i, frames[i], opacity[i], E+16*v, K+9*v);
        }
        std::stable_sort(list.begin(),list.end(),
            [](const Projected& a, const Projected& b){ return a.z < b.z; });
        float *zs = depth+size*v, *ts=alpha+size*v;
        std::fill_n(zs,size,0.f);
        std::fill_n(ts,size,1.f);
        for (const auto& p : list) composite(p,zs,ts);
        for (int i=0; i<size; ++i) {
            ts[i] = 1.f-std::abs(ts[i]);
            if (ts[i] > 0.f) zs[i] /= ts[i];
        }
    }
}
