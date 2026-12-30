// Host driver only. All arithmetic, classification and PLC outputs are RTL.
#define NOMINMAX
#include <windows.h>
#include "verilated.h"
#include "Vstream_sort.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <stdexcept>

constexpr size_t PIX=56*56;
struct Sim {
    VerilatedContext ctx;
    Vstream_sort dut;
    static VerilatedContext* setup(VerilatedContext& c) {
        c.threads(1); return &c;
    }
    Sim(): dut(setup(ctx)) {
        dut.flush_req=0;dut.pixel_valid=0;dut.pixel=0;dut.rst_n=0;
        for(int i=0;i<5;++i) edge();
        dut.rst_n=1; dut.eval();
    }
    ~Sim(){dut.final();}
    void edge() {
        dut.clk=1;dut.eval();
        dut.clk=0;dut.eval();
    }
    void run(const uint16_t* frames, size_t count, uint64_t id) {
        size_t sent=0, completed=0;
        int scores=0, age=-1, issued=-1;
        bool overlap=false;
        for(int t=0;t<static_cast<int>(count)*200000;++t) {
            if(dut.launch) issued=t;
            dut.pixel_valid=(sent<PIX*count);
            if(dut.pixel_valid && dut.pixel_ready) {
                if(dut.busy) overlap=true;
                dut.pixel=frames[sent++];
            }
            edge();
            if(dut.score_we) {
                if(dut.score_idx!=scores || scores>=5) throw std::runtime_error("score order");
                if(scores==0) std::cout<<"FRAME "<<id+completed<<"\n";
                std::cout<<"S "<<scores++<<" "<<static_cast<int32_t>(dut.score)<<"\n";
            }
            if(dut.decision) {
                if(issued<0 || scores!=5 || age>=0) throw std::runtime_error("decision order");
                std::cout<<"R "<<+dut.raw<<" "<<static_cast<int32_t>(dut.margin)<<" "
                    <<+dut.rejected<<" "<<+dut.lane<<" "<<(t-issued)*20<<"\n";
                scores=0;age=0;
            }
            if(age>=0) {
                std::cout<<"B "<<age<<" "<<+dut.valid<<" "<<+dut.lane<<"\n";
                if(age++==56) {
                    if(!dut.free_bus || dut.valid) throw std::runtime_error("bus busy");
                    age=-1;
                    std::cout<<"DONE\n"<<std::flush;
                    if(++completed==count) {
                        if(sent!=count*PIX || (count>1 && !overlap)) throw std::runtime_error("ping pong");
                        return;
                    }
                }
            }
        }
        throw std::runtime_error("RTL timeout");
    }
};
int main(int argc,char** argv) try {
    if(argc!=3) return 2;
    Sim sim;
    if(std::string(argv[1])=="--batch") {
        std::ifstream f(argv[2],std::ios::binary|std::ios::ate);
        if(!f || f.tellg()<=0 || (size_t)f.tellg()%(PIX*2)) return 3;
        std::vector<uint16_t> pixels((size_t)f.tellg()/2);
        f.seekg(0);
        if(!f.read((char*)pixels.data(),pixels.size()*2)) return 4;
        sim.run(pixels.data(),pixels.size()/PIX,1);
    } else if(std::string(argv[1])=="--shm") {
        HANDLE mem=OpenFileMappingA(FILE_MAP_READ,FALSE,argv[2]);
        if(!mem) return 5;
        auto pixels=static_cast<const uint16_t*>(MapViewOfFile(mem,FILE_MAP_READ,0,0,PIX*2));
        if(!pixels) return 6;
        uint64_t id;
        while(std::cin>>id) sim.run(pixels,1,id);
        UnmapViewOfFile(pixels); CloseHandle(mem);
    } else return 7;
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"ERROR: "<<e.what()<<"\n";return 8;
}
