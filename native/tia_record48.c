/* Offline projection of dual volume writes for the fixed 96-column four-voice
   kernel. The formulas follow Stella 7 TIA Audio and its Lanczos2 SDL path.
   Build with MSVC: cl /O2 /fp:precise /LD tia_record48.c
   Linux: cc -O2 -ffp-contract=off -fPIC -shared tia_record48.c -lm -o tia_record48.so
   macOS: cc -O2 -ffp-contract=off -dynamiclib tia_record48.c -o tia_record48.dylib */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

static int integral_old(int start, int width, int written) {
    int before = written-start;
    return before < 0 ? 0 : before > width ? width : before;
}

static void write_luts(int phase, int16_t out[2][2][32][32]) {
    int16_t mix[31];
    for (int i = 0; i <= 30; ++i)
        mix[i] = (int16_t)floor(32767.0 * (double)i / 30.0 * 60.0 / (30.0 + (double)i));
    int ends[2]={(37+228-phase)%228,(149+228-phase)%228};
    int widths[2]={116,112};
    if (ends[0]>ends[1]) {
        int t=ends[0];ends[0]=ends[1];ends[1]=t;
        widths[0]=112;widths[1]=116;
    }
    for (int special=0; special<2; ++special)
        for (int h=0; h<2; ++h) {
            int w=widths[h], start=ends[h]-w+1;
            int o0=integral_old(start,w,15);
            int o1=integral_old(start,w,special?39:30);
            for(int prev=0;prev<=30;++prev)for(int cur=0;cur<=30;++cur) {
                int old0=prev/2,new0=cur/2;
                int v0=(old0*o0+new0*(w-o0))/w;
                int v1=((prev-old0)*o1+(cur-new0)*(w-o1))/w;
                out[special][h][prev][cur]=mix[v0+v1];
            }
        }
}

static int gcd(int a, int b) {while(b){int z=a%b;a=b;b=z;}return a;}
static float sinc_f(float x) {
    const double pi=3.14159265358979323846;
    return x==0.f?1.f:(float)(sin(pi*(double)x)/pi/(double)x);
}

API int make_resampler(int step,int denominator,float *kernel,int n) {
    if (n!=denominator/gcd(step,denominator))return -1;
    int t=0;
    for(int i=0;i<n;++i){
        float c=(float)t/(float)denominator;
        for(int j=0;j<4;j++){
            float x=c-(float)j+2.f-1.f;
            kernel[4*i+j]=sinc_f(x)*sinc_f(x/2.f)*.75f;
        }
        t=(t+step)%denominator;
    }
    return 0;
}

API int render_pairs(const int8_t* input,int n,int phase,int first_line,int16_t* half) {
    int16_t lut[2][2][32][32]={0};
    write_luts(phase,lut);
    int prev=16,line=first_line;
    for(int i=0;i<n;++i) {
        int sample=(int)input[i];
        if(sample%8 || sample < -128 || sample > 112)return -1;
        int cur=sample/8+16,sp=(line==37);
        half[2*i]=lut[sp][0][prev][cur];half[2*i+1]=lut[sp][1][prev][cur];
        prev=cur;
        if(++line==262)line=0;
    }
    return 0;
}

API int resample_capture(const int16_t *half,int n,int step,int denom,const float *kernels,int nk,
                         float highpass_alpha,float initial_voltage,float *y,int length) {
    float ring[4]={0,0,0,0},last_x=initial_voltage,last_y=0.f;
    int index=0,phase=0,t=0,cursor=0;
    for(int i=0;i<length;++i) {
        const float *k=&kernels[phase*4];
        float a=0.f; for(int j=0;j<4;++j)a+=k[j]*ring[(index+j)&3];
        y[i]=a;
        if(++phase==nk)phase=0;
        t+=step;
        while(t>=denom){
            t-=denom;
            if(cursor>=n)return i+1==length?0:-2;
            float x=half[cursor++]/32767.f;
            float d=highpass_alpha*(last_y+x-last_x);
            last_x=x;last_y=d;
            ring[index]=d;index=(index+1)&3;
        }
    }
    return 0;
}
