// One independent copy of the generated circuit per thread, no CNN math here.
// DUT state persists between short kernel launches on Windows.
struct State { DUT circuit; int loaded, count, launch, age, done, error; };
extern "C" __global__ void sim(unsigned char* state,const SData* inputs,const unsigned* rom,int* output,int size,int start,int clocks){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=size)return;
    State& s=((State*)state)[id];
    auto& d=s.circuit;
    auto& io=d.__VprimaryPorts;
    int* r=output+128*id;
    if(!start){
        load_rom(d,rom);
        s.age=-1; s.launch=-1;
    }
    for(int i=start;i<start+clocks&&!s.done;++i){
        io.rst_n=(i>=5);
        io.pixel_valid=(i>=5 && s.loaded<3136);
        if(io.pixel_valid)io.pixel=inputs[id*3136+s.loaded];
        io.clk=0;
        DUT___eval_ico(&d,1);
        if(io.launch)s.launch=i;
        if(io.pixel_ready&&io.pixel_valid)++s.loaded;
        io.clk=1;
        DUT___eval_ico(&d,1);
        // This generated top has only posedge clk and negedge rst_n.
        // Reset starts low, then rises once. Every posedge triggers NBA bit 0.
        d.__VnbaTriggered[0]=1;
        DUT___eval_nba(&d);
        if(io.score_we){
            if(io.score_idx!=s.count||s.count>=5)s.error=1;
            else r[s.count++]=io.score;
        }
        if(io.decision){
            if(s.count!=5||s.launch<0||s.age!=-1)s.error=2;
            r[5]=io.raw;r[6]=io.margin;r[7]=io.rejected;r[8]=io.lane;r[9]=(i-s.launch)*20;
            s.age=0;
        }
        if(s.age>=0){
            r[10+2*s.age]=io.valid;
            r[11+2*s.age]=io.lane;
            if(++s.age==57){
                if(!io.free_bus||io.valid||s.loaded!=3136)s.error=3;
                r[124]=s.error; r[125]=1; s.done=1;
            }
        }
    }
}
static_assert(sizeof(State)<=131072,"circuit state allocation");
