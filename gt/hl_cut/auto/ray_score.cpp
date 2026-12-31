// Per-pose likelihood on the actual five calibrated observations, in board mm.
#include <algorithm>
#include <cmath>
#include <cstdint>
using namespace std;
struct Vec{
    float x,y,z;
    Vec operator+(Vec b)const{return {x+b.x,y+b.y,z+b.z};}
    Vec operator-(Vec b)const{return {x-b.x,y-b.y,z-b.z};}
    float dot(Vec b)const{return x*b.x+y*b.y+z*b.z;}
    Vec rotate(const float *r)const{
        return {x*r[0]+y*r[1]+z*r[2],x*r[4]+y*r[5]+z*r[6],x*r[8]+y*r[9]+z*r[10]};
    }
    Vec at(const float *r)const{return rotate(r)+Vec{r[3],r[7],r[11]};}
};
struct Texel{Vec p,n;float cap;};
extern "C" void likelihood(int count,int n,int W,int H,int dw,int dh,int apple,
  const float *poses,const Texel *sample,const float *cams,const uint8_t *labels,
  const uint16_t *depth,const uint8_t *color,float *out){
 #ifdef _OPENMP
 #pragma omp parallel for num_threads(6) schedule(static) if(count>=110)
 #endif
 for(int a=0;a<count;a++){
    const float *r=poses+a*12;
    float sum=0.f,weight=0.f;
    for(int j=0;j<5;j++){
        const float *c=cams+j*42;
        if(!c[41])continue;
        float good=0,tot=0;
        Vec dir={c[37]-r[3],c[38]-r[7],c[39]-r[11]};
        float inv=1.f/sqrtf(1.f+dir.dot(dir));
        Vec local={dir.x*r[0]+dir.y*r[4]+dir.z*r[8],dir.x*r[1]+dir.y*r[5]+dir.z*r[9],dir.x*r[2]+dir.y*r[6]+dir.z*r[10]};
        for(int i=0;i<n;i++){
            const auto &u=sample[i];
            float cos=local.dot(u.n)*inv;
            if(cos<.02f)continue;
            Vec p=u.p.at(r), t=p.at(c);
            if(t.z<=10.f)continue;
            float x=t.x/t.z,y=t.y/t.z,d=x*x+y*y;
            float scale=1.f+d*(c[16]+d*(c[17]+d*c[20]));
            int U=int(.5f+c[14]+c[12]*(x*scale+2*c[18]*x*y+c[19]*(d+2*x*x)));
            int V=int(.5f+c[15]+c[13]*(y*scale+2*c[19]*x*y+c[18]*(d+2*y*y)));
            if(unsigned(U)>=unsigned(W)||unsigned(V)>=unsigned(H))continue;
            int ix=U+W*V;
            auto mask=labels[j*W*H+ix];
            float w=.44f+.56f*cos;
            tot+=w;
            if((mask&6) && !(mask&1)){good+=w*.21f;continue;}
            float score=(mask&1)? .82f : -.19f;
            Vec z=p.at(c+21);
            int X=int(.5f+c[35]+c[33]*z.x/z.z),Y=int(.5f+c[36]+c[34]*z.y/z.z);
            if(unsigned(X)<unsigned(dw)&&unsigned(Y)<unsigned(dh)){
                float surface=depth[(j*dh+Y)*dw+X];
                if(surface>100.f&&surface<3000.f){
                    float e=(surface-z.z-c[40])*.11f;
                    if(e<-2.6f)score=.13f; // in front of predicted surface
                    else score+=.58f/(1+e*e)-(e>1.6f?.41f:.09f);
                }
            }
            if(apple&&j==4&&(mask&1)){
                auto col=color[ix];
                if(col)score+=(col==2)==bool(u.cap)?.33f:-.43f;
            }
            good+=score*w;
        }
        if(tot>1.f){
            float g=(j==4?2.6f:1.f);
            sum+=g*good/tot;
            weight+=g;
        }
    }
    out[a]=sum/max(.1f,weight);
 }
}
