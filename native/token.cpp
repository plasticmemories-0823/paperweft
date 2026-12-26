// Sparse token and boundary log-loss with one adaptive learning rate per feature.
// Input consists of consecutive little-endian rows, one bit mask and 48 indices.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using U=std::uint32_t;
constexpr U labels=20, width=1<<19, slots=48, batch=16384;
using Scores=std::array<float,labels>;
struct Row {U mask; std::array<U, slots> keys;};
static_assert(sizeof(Row)==196 && std::endian::native==std::endian::little);
void fit(char const* input, char const* output, int epochs){
    std::ifstream f(input, std::ios::binary|std::ios::ate);
    auto end=f.tellg();
    if(!f || end<=0 || end%sizeof(Row)!=0 || end>2000000000)throw std::runtime_error("bad source");
    unsigned n=unsigned(end/sizeof(Row));
    std::vector<Scores> weights(width);
    std::vector<float> grad(width,1.f);
    std::vector<Row> data(batch);
    std::vector<U> blocks((n+batch-1)/batch);
    std::iota(blocks.begin(),blocks.end(),0);
    std::mt19937 rng(1217);
    for(int epoch=0;epoch<epochs;++epoch){
        double loss=0;
        std::shuffle(blocks.begin(),blocks.end(),rng);
        for(U k:blocks){
            const U first=k*batch,count=std::min(n-first,batch);
            f.seekg(first*sizeof(Row));
            if(!f.read((char*)data.data(),count*sizeof(Row)))throw std::runtime_error("short training file");
            std::shuffle(data.begin(),data.begin()+count,rng);
            for(U pos=0;pos<count;++pos){
                auto const& row=data[pos]; Scores s{};
                for(U key:row.keys){
                    if(key>=width)throw std::runtime_error("invalid coordinate");
                    for(U j=0;j<labels;++j)s[j]+=weights[key][j];
                }
                float norm=0;
                for(U j=0;j<labels;++j){
                    const bool y=(row.mask>>j)&1;
                    float z=std::clamp(s[j],-20.f,20.f);
                    float q=1.f/(1.f+std::exp(-z));
                    s[j]=float(y)-q;
                    norm+=s[j]*s[j];
                    if(j<10)loss+=y?std::log1p(std::exp(-z)):std::log1p(std::exp(z));
                }
                for(U key:row.keys){
                    grad[key]+=norm;
                    float lr=.12f/std::sqrt(grad[key]);
                    for(U j=0;j<labels;++j)weights[key][j]+=lr*s[j];
                }
            }
        }
        std::cerr<<"epoch "<<epoch+1<<" documents' tokens "<<n<<" loss "<<loss/n<<"\n";
    }
    std::ofstream dest(output,std::ios::binary);
    if(!dest.write((char*)weights.data(),sizeof(Scores)*weights.size()))throw std::runtime_error("write failed");
}
}
int main(int argc,char** argv){
    if(argc!=4)return 2;
    try {
        int epochs=std::stoi(argv[3]);
        if(epochs<1 || epochs>40)return 2;
        fit(argv[1],argv[2],epochs);
    } catch(std::exception const& e) {std::cerr<<e.what()<<"\n";return 1;}
}
