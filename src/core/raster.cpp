// Opaque projection for calibrated pinhole and native fisheye pixels. All distances in mm.
// Fisheye projection is evaluated at each vertex (no rectification). The caller supplies a
// finely tessellated mesh. Integer coordinates denote pixel centers.
#include <algorithm>
#include <cmath>
#include <cstdint>
using std::min;
using std::max;
extern "C" void draw_surface(int width,int height,int nf,const int32_t *tri,
    const float *xy,const float *depth,int32_t tag,int32_t offset,float *z,
    int32_t *id,int32_t *face,float *uv)
{
    for (int f=0;f<nf;++f){
        int a=tri[3*f],b=tri[3*f+1],c=tri[3*f+2];
        if (depth[a]<=1 || depth[b]<=1 || depth[c]<=1) continue;
        float ax=xy[2*a],ay=xy[2*a+1],bx=xy[2*b],by=xy[2*b+1],cx=xy[2*c],cy=xy[2*c+1];
        float xmax=max(ax,max(bx,cx)),xmin=min(ax,min(bx,cx));
        float ymax=max(ay,max(by,cy)),ymin=min(ay,min(by,cy));
        if (xmax<0 || xmin>width-1 || ymax<0 || ymin>height-1)continue;
        int x0=int(ceil(max(xmin,0.f))),x1=int(floor(min(xmax,float(width-1))));
        int y0=int(ceil(max(ymin,0.f))),y1=int(floor(min(ymax,float(height-1))));
        if (x0>x1 || y0>y1)continue;
        float xu=bx-ax,yu=by-ay,xv=cx-ax,yv=cy-ay;
        float det=xu*yv-xv*yu;
        if (fabs(det)<1.e-8f) continue;
        float inv=1.f/det;
        float da=1.f/depth[a],db=1.f/depth[b],dc=1.f/depth[c];
        for (int y=y0;y<=y1;++y){
            float dy=y-ay;
            for(int x=x0;x<=x1;++x){
                float dx=x-ax;
                float u=(dx*yv-dy*xv)*inv;
                float v=(dy*xu-dx*yu)*inv;
                if (u<-.000025f || v<-.000025f || u+v>1.000025f) continue;
                int p=y*width+x;
                float d=1.f/((1.f-u-v)*da+u*db+v*dc);
                if (d>=z[p])continue;
                z[p]=d;id[p]=tag;face[p]=offset+f;
                if (uv){uv[2*p]=u*db*d;uv[2*p+1]=v*dc*d;}
            }
        }
    }
}


extern "C" void raster_sign(int width,int height,int layers,int nf,const int32_t *tri,
    const float *xy,const float *depth,int16_t *hits)
{
    for(int f=0;f<nf;f++){
        int a=tri[3*f],b=tri[3*f+1],c=tri[3*f+2];
        double ax=xy[2*a],ay=xy[2*a+1],bx=xy[2*b],by=xy[2*b+1],cx=xy[2*c],cy=xy[2*c+1];
        int x0=int(ceil(min(ax,min(bx,cx)))),x1=int(floor(max(ax,max(bx,cx))));
        int y0=int(ceil(min(ay,min(by,cy)))),y1=int(floor(max(ay,max(by,cy))));
        double xu=bx-ax,yu=by-ay,xv=cx-ax,yv=cy-ay;
        double det=xu*yv-xv*yu;
        if (fabs(det)<1.e-12)continue;
        for(int y=max(0,y0);y<=min(height-1,y1);++y){
            for(int x=max(0,x0);x<=min(width-1,x1);++x){
                double u=((x-ax)*yv-(y-ay)*xv)/det,v=((y-ay)*xu-(x-ax)*yu)/det;
                if(u<0. || v<0. || u+v>1.)continue;
                int z=int(ceil(depth[a]*(1.-u-v)+depth[b]*u+depth[c]*v));
                if(z>=0 && z<layers)hits[(z*height+y)*width+x]+=det<0?1:-1;
            }
        }
    }
}
