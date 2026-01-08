#import <Metal/Metal.h>

#include <unordered_map>
#include <mutex>

const char* kernelSource =  \
"#include <metal_stdlib>\n" \
"using namespace metal; \n" \
"kernel void DreamyMistKernel(constant int& p_Width [[buffer (11)]], constant int& p_Height [[buffer (12)]], \n" \
"                             constant float& p_Threshold [[buffer (13)]], \n" \
"                             constant float& p_Strength [[buffer (14)]], \n" \
"                             constant float& p_BlurSize [[buffer (15)]], \n" \
"                             const device float* p_Input [[buffer (0)]], \n" \
"                             device float* p_Output [[buffer (8)]], \n" \
"                             uint2 id [[ thread_position_in_grid ]]) \n" \
"{                                                                                                                                                       \n" \
"   if ((id.x < p_Width) && (id.y < p_Height))                                                                                                           \n" \
"   {                                                                                                                                                    \n" \
"       float rSum = 0; float gSum = 0; float bSum = 0; int count = 0;                                                                                   \n" \
"       int radius = int(p_BlurSize);                                                                                                                    \n" \
"       if (radius < 0) radius = 0;                                                                                                                      \n" \
"                                                                                                                                                        \n" \
"       for (int ky = -radius; ky <= radius; ++ky) {                                                                                                     \n" \
"           int sy = clamp(int(id.y) + ky, 0, p_Height - 1);                                                                                             \n" \
"           for (int kx = -radius; kx <= radius; ++kx) {                                                                                                 \n" \
"               int sx = clamp(int(id.x) + kx, 0, p_Width - 1);                                                                                          \n" \
"               int idx = ((sy * p_Width) + sx) * 4;                                                                                                     \n" \
"               rSum += p_Input[idx + 0];                                                                                                                \n" \
"               gSum += p_Input[idx + 1];                                                                                                                \n" \
"               bSum += p_Input[idx + 2];                                                                                                                \n" \
"               count++;                                                                                                                                 \n" \
"           }                                                                                                                                            \n" \
"       }                                                                                                                                                \n" \
"                                                                                                                                                        \n" \
"       float rBlur = rSum / float(count);                                                                                                               \n" \
"       float gBlur = gSum / float(count);                                                                                                               \n" \
"       float bBlur = bSum / float(count);                                                                                                               \n" \
"                                                                                                                                                        \n" \
"       float luma = 0.2126 * rBlur + 0.7152 * gBlur + 0.0722 * bBlur;                                                                                   \n" \
"       float mask = smoothstep(p_Threshold, min(p_Threshold + 0.1, 1.0), luma);                                                                         \n" \
"                                                                                                                                                        \n" \
"       int centerIdx = ((id.y * p_Width) + id.x) * 4;                                                                                                   \n" \
"       p_Output[centerIdx + 0] = p_Input[centerIdx + 0] + rBlur * mask * p_Strength;                                                                    \n" \
"       p_Output[centerIdx + 1] = p_Input[centerIdx + 1] + gBlur * mask * p_Strength;                                                                    \n" \
"       p_Output[centerIdx + 2] = p_Input[centerIdx + 2] + bBlur * mask * p_Strength;                                                                    \n" \
"       p_Output[centerIdx + 3] = p_Input[centerIdx + 3];                                                                                                \n" \
"   }                                                                                                                                                    \n" \
"}                                                                                                                                                       \n";

std::mutex s_PipelineQueueMutex;
typedef std::unordered_map<id<MTLCommandQueue>, id<MTLComputePipelineState>> PipelineQueueMap;
PipelineQueueMap s_PipelineQueueMap;

void RunMetalKernel(void* p_CmdQ, int p_Width, int p_Height, float p_Threshold, float p_Strength, float p_BlurSize, const float* p_Input, float* p_Output)
{
    const char* kernelName = "DreamyMistKernel";

    id<MTLCommandQueue>            queue = static_cast<id<MTLCommandQueue> >(p_CmdQ);
    id<MTLDevice>                  device = queue.device;
    id<MTLLibrary>                 metalLibrary;     // Metal library
    id<MTLFunction>                kernelFunction;   // Compute kernel
    id<MTLComputePipelineState>    pipelineState;    // Metal pipeline
    NSError* err;

    std::unique_lock<std::mutex> lock(s_PipelineQueueMutex);

    const auto it = s_PipelineQueueMap.find(queue);
    if (it == s_PipelineQueueMap.end())
    {
        id<MTLLibrary>                 metalLibrary;     // Metal library
        id<MTLFunction>                kernelFunction;   // Compute kernel
        NSError* err;

        MTLCompileOptions* options = [MTLCompileOptions new];
        options.fastMathEnabled = YES;
        if (!(metalLibrary    = [device newLibraryWithSource:@(kernelSource) options:options error:&err]))
        {
            fprintf(stderr, "Failed to load metal library, %s\n", err.localizedDescription.UTF8String);
            return;
        }
        [options release];
        if (!(kernelFunction  = [metalLibrary newFunctionWithName:[NSString stringWithUTF8String:kernelName]/* constantValues : constantValues */]))
        {
            fprintf(stderr, "Failed to retrieve kernel\n");
            [metalLibrary release];
            return;
        }
        if (!(pipelineState   = [device newComputePipelineStateWithFunction:kernelFunction error:&err]))
        {
            fprintf(stderr, "Unable to compile, %s\n", err.localizedDescription.UTF8String);
            [metalLibrary release];
            [kernelFunction release];
            return;
        }

        s_PipelineQueueMap[queue] = pipelineState;

        //Release resources
        [metalLibrary release];
        [kernelFunction release];
    }
    else
    {
        pipelineState = it->second;
    }

    id<MTLBuffer> srcDeviceBuf = reinterpret_cast<id<MTLBuffer> >(const_cast<float *>(p_Input));
    id<MTLBuffer> dstDeviceBuf = reinterpret_cast<id<MTLBuffer> >(p_Output);

    id<MTLCommandBuffer> commandBuffer = [queue commandBuffer];
    commandBuffer.label = [NSString stringWithFormat:@"DreamyMistKernel"];

    id<MTLComputeCommandEncoder> computeEncoder = [commandBuffer computeCommandEncoder];
    [computeEncoder setComputePipelineState:pipelineState];

    int exeWidth = [pipelineState threadExecutionWidth];
    MTLSize threadGroupCount = MTLSizeMake(exeWidth, 1, 1);
    MTLSize threadGroups     = MTLSizeMake((p_Width + exeWidth - 1)/exeWidth, p_Height, 1);

    [computeEncoder setBuffer:srcDeviceBuf offset: 0 atIndex: 0];
    [computeEncoder setBuffer:dstDeviceBuf offset: 0 atIndex: 8];
    [computeEncoder setBytes:&p_Width length:sizeof(int) atIndex:11];
    [computeEncoder setBytes:&p_Height length:sizeof(int) atIndex:12];
    [computeEncoder setBytes:&p_Threshold length:sizeof(float) atIndex:13];
    [computeEncoder setBytes:&p_Strength length:sizeof(float) atIndex:14];
    [computeEncoder setBytes:&p_BlurSize length:sizeof(float) atIndex:15];

    [computeEncoder dispatchThreadgroups:threadGroups threadsPerThreadgroup: threadGroupCount];

    [computeEncoder endEncoding];
    [commandBuffer commit];
}
