
// Phase 12. Decode one independent latent stream per tile and channel.
// The stream starts with one coarse value. Its other 63 symbols are signed
// corrections for three successive spatial refinements.
inline uint pyramidBits(device const uint *src, uint bit, uint words) {
    uint i = min(bit >> 5, words-2);
    uint s = bit & 31;
    return (src[i] >> s) | ((src[i+1] << 1) << (31-s));
}

kernel void pyramidUnpack(device const uint *page, device const uchar *params,
                          device ushort *coeff, constant uint4 &dims,
                          uint job [[thread_position_in_grid]]) {
    uint w=dims.x, jobs=w*dims.y/16;
    if(job>=jobs) return;
    uint base = dims.z+jobs;
    uint address = page[dims.z+job];
    uint bit=(address & 0x0fffffff)*8;
    device const uint *src = page+base;
    uint words=dims.w-base;
    device const uchar2 *lookup=reinterpret_cast<device const uchar2 *>(params+32768)
                                + (address>>28)*256;
    uint tile=job>>2;
    uint origin=(tile/(w/8)*8*w+tile%(w/8)*8)*4+(job&3);
    coeff[origin]=ushort(pyramidBits(src,bit,words));
    bit+=16;
    #pragma clang loop unroll(disable)
    for(uint k=1;k<64;++k) {
        uint packed=pyramidBits(src,bit,words);
        uchar2 token=lookup[packed&255];
        uint suffix=uint(max(1,int(token.y)) - 1);
        uint high=1u<<suffix;
        uint z=token.y ? high | ((packed>>token.x)&(high-1)) : 0;
        uint value=(z>>1) ^ (0u-(z&1));
        coeff[origin+4*((k/8)*w+k%8)]=ushort(value);
        bit+=token.x+suffix;
    }
}

inline uint4 pyramidBin(int4 v){
    return min(15u,32u-clz(uint4(abs(v))));
}

// A square predicts diagonal samples first. The next pass uses those
// samples and the previous scale to predict axial samples on a diamond.
kernel void pyramidRefine(device ushort4 *values,device const uchar *gate,
                          constant uint4 &dims, uint i [[thread_position_in_grid]]) {
    uint w=dims.x,h=dims.y,s=dims.z,axial=dims.w;
    uint cols=w/(2*s);
    uint y=(axial ? i/cols : (i/cols)*2+1)*s;
    if(y>=h) return;
    uint x=(2*(i%cols) + (axial ? 1-(y/s)%2 : 1))*s;
    uint l=x>=s?x-s:x+w-s, r=x+s<w?x+s:x+s-w;
    uint t=(y>=s?y-s:s)*w, b=(y+s<h?y+s:y-s)*w;
    int4 a=int4(values[(axial?y*w:t)+l]);
    int4 f=int4(values[(axial?y*w:b)+r]);
    int4 c=int4(values[t+(axial?x:r)]);
    int4 d=int4(values[b+(axial?x:l)]);
    uint4 index=uint4(0,8192,16384,24576)+4096*axial+pyramidBin(a-f)*256u
                +pyramidBin(c-d)*16u+pyramidBin(a+f-c-d);
    int4 weight=int4(gate[index.x],gate[index.y],gate[index.z],gate[index.w]);
    int4 predicted=((a+f)*weight+(c+d)*(256-weight)+256)>>9;
    values[y*w+x]=ushort4(predicted+int4(values[y*w+x]));
}
