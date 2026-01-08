#include "DreamyMistPlugin.h"

#include <stdio.h>
#include <vector>
#include <cmath>
#include <algorithm>

#include "ofxsImageEffect.h"
#include "ofxsInteract.h"
#include "ofxsMultiThread.h"
#include "ofxsProcessing.h"
#include "ofxsLog.h"
#include "ofxDrawSuite.h"
#include "ofxsSupportPrivate.h"

#define kPluginName "Dreamy Mist"
#define kPluginGrouping "OpenFX Sample"
#define kPluginDescription "Creates a dreamy mist effect by blurring highlights and blending them back."
#define kPluginIdentifier "com.OpenFX.DreamyMist"
#define kPluginVersionMajor 1
#define kPluginVersionMinor 0

#define kSupportsTiles false
#define kSupportsMultiResolution false
#define kSupportsMultipleClipPARs false

////////////////////////////////////////////////////////////////////////////////

class DreamyMistProcessor : public OFX::ImageProcessor
{
public:
    explicit DreamyMistProcessor(OFX::ImageEffect& p_Instance);

    virtual void processImagesCUDA();
    virtual void processImagesOpenCL();
    virtual void processImagesMetal();
    virtual void multiThreadProcessImages(OfxRectI p_ProcWindow);

    void setSrcImg(OFX::Image* p_SrcImg);
    void setMistParams(float p_Threshold, float p_Strength, float p_BlurSize);

private:
    OFX::Image* _srcImg;
    float _threshold;
    float _strength;
    float _blurSize;
};

DreamyMistProcessor::DreamyMistProcessor(OFX::ImageEffect& p_Instance)
    : OFX::ImageProcessor(p_Instance)
{
}

#ifndef __APPLE__
extern void RunCudaKernel(void* p_Stream, int p_Width, int p_Height, float p_Threshold, float p_Strength, float p_BlurSize, const float* p_Input, float* p_Output);
#endif

void DreamyMistProcessor::processImagesCUDA()
{
#ifndef __APPLE__
    const OfxRectI& bounds = _srcImg->getBounds();
    const int width = bounds.x2 - bounds.x1;
    const int height = bounds.y2 - bounds.y1;

    float* input = static_cast<float*>(_srcImg->getPixelData());
    float* output = static_cast<float*>(_dstImg->getPixelData());

    RunCudaKernel(_pCudaStream, width, height, _threshold, _strength, _blurSize, input, output);
#endif
}

#ifdef __APPLE__
extern void RunMetalKernel(void* p_CmdQ, int p_Width, int p_Height, float p_Threshold, float p_Strength, float p_BlurSize, const float* p_Input, float* p_Output);
#endif

void DreamyMistProcessor::processImagesMetal()
{
#ifdef __APPLE__
    const OfxRectI& bounds = _srcImg->getBounds();
    const int width = bounds.x2 - bounds.x1;
    const int height = bounds.y2 - bounds.y1;

    float* input = static_cast<float*>(_srcImg->getPixelData());
    float* output = static_cast<float*>(_dstImg->getPixelData());

    RunMetalKernel(_pMetalCmdQ, width, height, _threshold, _strength, _blurSize, input, output);
#endif
}

extern void RunOpenCLKernel(void* p_CmdQ, int p_Width, int p_Height, float p_Threshold, float p_Strength, float p_BlurSize, const float* p_Input, float* p_Output);

void DreamyMistProcessor::processImagesOpenCL()
{
    const OfxRectI& bounds = _srcImg->getBounds();
    const int width = bounds.x2 - bounds.x1;
    const int height = bounds.y2 - bounds.y1;

    float* input = static_cast<float*>(_srcImg->getPixelData());
    float* output = static_cast<float*>(_dstImg->getPixelData());

    RunOpenCLKernel(_pOpenCLCmdQ, width, height, _threshold, _strength, _blurSize, input, output);
}

void DreamyMistProcessor::multiThreadProcessImages(OfxRectI p_ProcWindow)
{
    // Simple box blur radius
    int radius = static_cast<int>(_blurSize);
    if (radius < 0) radius = 0;

    const OfxRectI& srcBounds = _srcImg->getBounds();

    for (int y = p_ProcWindow.y1; y < p_ProcWindow.y2; ++y)
    {
        if (_effect.abort()) break;

        float* dstPix = static_cast<float*>(_dstImg->getPixelAddress(p_ProcWindow.x1, y));

        for (int x = p_ProcWindow.x1; x < p_ProcWindow.x2; ++x)
        {
            // Box Blur
            float rSum = 0, gSum = 0, bSum = 0;
            int count = 0;

            for (int ky = -radius; ky <= radius; ++ky)
            {
                int sampleY = std::min(std::max(y + ky, srcBounds.y1), srcBounds.y2 - 1);

                for (int kx = -radius; kx <= radius; ++kx)
                {
                    int sampleX = std::min(std::max(x + kx, srcBounds.x1), srcBounds.x2 - 1);
                    float* srcPix = static_cast<float*>(_srcImg->getPixelAddress(sampleX, sampleY));
                    if (srcPix) {
                         rSum += srcPix[0];
                         gSum += srcPix[1];
                         bSum += srcPix[2];
                         count++;
                    }
                }
            }

            float rBlur = count > 0 ? rSum / count : 0;
            float gBlur = count > 0 ? gSum / count : 0;
            float bBlur = count > 0 ? bSum / count : 0;

            // Luma of blur
            float luma = 0.2126f * rBlur + 0.7152f * gBlur + 0.0722f * bBlur;

            // Threshold
            float mask = (luma > _threshold) ? 1.0f : 0.0f; // Hard threshold for simplicity, can be smoothstep
            // Or smoothstep
            float t1 = _threshold;
            float t2 = _threshold + 0.1f;
            if (t2 > 1.0f) t2 = 1.0f;
            if (t1 > 0.99f) t1 = 0.99f;

            if (luma < t1) mask = 0.0f;
            else if (luma > t2) mask = 1.0f;
            else mask = (luma - t1) / (t2 - t1);

            // Get original pixel
            float* centerPix = static_cast<float*>(_srcImg->getPixelAddress(x, y));
            float rOrig = centerPix ? centerPix[0] : 0;
            float gOrig = centerPix ? centerPix[1] : 0;
            float bOrig = centerPix ? centerPix[2] : 0;
            float aOrig = centerPix ? centerPix[3] : 1.0f;

            // Mist Effect: Add blur to original based on mask and strength
            // Usually mist/glow is Screen or Add. Here we just Add scaled by strength.
            dstPix[0] = rOrig + rBlur * mask * _strength;
            dstPix[1] = gOrig + gBlur * mask * _strength;
            dstPix[2] = bOrig + bBlur * mask * _strength;
            dstPix[3] = aOrig;

            // increment the dst pixel
            dstPix += 4;
        }
    }
}

void DreamyMistProcessor::setSrcImg(OFX::Image* p_SrcImg)
{
    _srcImg = p_SrcImg;
}

void DreamyMistProcessor::setMistParams(float p_Threshold, float p_Strength, float p_BlurSize)
{
    _threshold = p_Threshold;
    _strength = p_Strength;
    _blurSize = p_BlurSize;
}

////////////////////////////////////////////////////////////////////////////////
/** @brief The plugin that does our work */
class DreamyMistPlugin : public OFX::ImageEffect
{
public:
    explicit DreamyMistPlugin(OfxImageEffectHandle p_Handle);

    /* Override the render */
    virtual void render(const OFX::RenderArguments& p_Args);

    /* Override is identity */
    virtual bool isIdentity(const OFX::IsIdentityArguments& p_Args, OFX::Clip*& p_IdentityClip, double& p_IdentityTime);

    /* Override changedParam */
    virtual void changedParam(const OFX::InstanceChangedArgs& p_Args, const std::string& p_ParamName);

    /* Override changed clip */
    virtual void changedClip(const OFX::InstanceChangedArgs& p_Args, const std::string& p_ClipName);

    /* Set up and run a processor */
    void setupAndProcess(DreamyMistProcessor &p_Processor, const OFX::RenderArguments& p_Args);

private:
    // Does not own the following pointers
    OFX::Clip* m_DstClip;
    OFX::Clip* m_SrcClip;

    OFX::DoubleParam* m_Threshold;
    OFX::DoubleParam* m_Strength;
    OFX::DoubleParam* m_BlurSize;
};

DreamyMistPlugin::DreamyMistPlugin(OfxImageEffectHandle p_Handle)
    : ImageEffect(p_Handle)
{
    m_DstClip = fetchClip(kOfxImageEffectOutputClipName);
    m_SrcClip = fetchClip(kOfxImageEffectSimpleSourceClipName);

    m_Threshold = fetchDoubleParam("Threshold");
    m_Strength = fetchDoubleParam("Strength");
    m_BlurSize = fetchDoubleParam("BlurSize");
}

void DreamyMistPlugin::render(const OFX::RenderArguments& p_Args)
{
    if ((m_DstClip->getPixelDepth() == OFX::eBitDepthFloat) && (m_DstClip->getPixelComponents() == OFX::ePixelComponentRGBA))
    {
        DreamyMistProcessor processor(*this);
        setupAndProcess(processor, p_Args);
    }
    else
    {
        OFX::throwSuiteStatusException(kOfxStatErrUnsupported);
    }
}

bool DreamyMistPlugin::isIdentity(const OFX::IsIdentityArguments& p_Args, OFX::Clip*& p_IdentityClip, double& p_IdentityTime)
{
    double strength = m_Strength->getValueAtTime(p_Args.time);

    if (strength <= 0.0)
    {
        p_IdentityClip = m_SrcClip;
        p_IdentityTime = p_Args.time;
        return true;
    }

    return false;
}

void DreamyMistPlugin::changedParam(const OFX::InstanceChangedArgs& p_Args, const std::string& p_ParamName)
{
    // No dynamic parameter enabling/disabling needed for now
}

void DreamyMistPlugin::changedClip(const OFX::InstanceChangedArgs& p_Args, const std::string& p_ClipName)
{
    // No specific clip change handling
}

void DreamyMistPlugin::setupAndProcess(DreamyMistProcessor& p_Processor, const OFX::RenderArguments& p_Args)
{
    // Get the dst image
    std::unique_ptr<OFX::Image> dst(m_DstClip->fetchImage(p_Args.time));
    OFX::BitDepthEnum dstBitDepth = dst->getPixelDepth();
    OFX::PixelComponentEnum dstComponents = dst->getPixelComponents();

    // Get the src image
    std::unique_ptr<OFX::Image> src(m_SrcClip->fetchImage(p_Args.time));
    OFX::BitDepthEnum srcBitDepth = src->getPixelDepth();
    OFX::PixelComponentEnum srcComponents = src->getPixelComponents();

    // Check to see if the bit depth and number of components are the same
    if ((srcBitDepth != dstBitDepth) || (srcComponents != dstComponents))
    {
        OFX::throwSuiteStatusException(kOfxStatErrValue);
    }

    double threshold = m_Threshold->getValueAtTime(p_Args.time);
    double strength = m_Strength->getValueAtTime(p_Args.time);
    double blurSize = m_BlurSize->getValueAtTime(p_Args.time);

    // Set the images
    p_Processor.setDstImg(dst.get());
    p_Processor.setSrcImg(src.get());

    // Setup OpenCL and CUDA Render arguments
    p_Processor.setGPURenderArgs(p_Args);

    // Set the render window
    p_Processor.setRenderWindow(p_Args.renderWindow);

    // Set the params
    p_Processor.setMistParams(threshold, strength, blurSize);

    // Call the base class process member, this will call the derived templated process code
    p_Processor.process();
}

////////////////////////////////////////////////////////////////////////////////

using namespace OFX;

DreamyMistPluginFactory::DreamyMistPluginFactory()
    : OFX::PluginFactoryHelper<DreamyMistPluginFactory>(kPluginIdentifier, kPluginVersionMajor, kPluginVersionMinor)
{
}

void DreamyMistPluginFactory::describe(OFX::ImageEffectDescriptor& p_Desc)
{
    // Basic labels
    p_Desc.setLabels(kPluginName, kPluginName, kPluginName);
    p_Desc.setPluginGrouping(kPluginGrouping);
    p_Desc.setPluginDescription(kPluginDescription);

    // Add the supported contexts, only filter at the moment
    p_Desc.addSupportedContext(eContextFilter);
    p_Desc.addSupportedContext(eContextGeneral);

    // Add supported pixel depths
    p_Desc.addSupportedBitDepth(eBitDepthFloat);

    // Set a few flags
    p_Desc.setSingleInstance(false);
    p_Desc.setHostFrameThreading(false);
    p_Desc.setSupportsMultiResolution(kSupportsMultiResolution);
    p_Desc.setSupportsTiles(kSupportsTiles);
    p_Desc.setTemporalClipAccess(false);
    p_Desc.setRenderTwiceAlways(false);
    p_Desc.setSupportsMultipleClipPARs(kSupportsMultipleClipPARs);

    // Setup OpenCL render capability flags
    p_Desc.setSupportsOpenCLRender(true);

    // Setup CUDA render capability flags on non-Apple system
#ifndef __APPLE__
    p_Desc.setSupportsCudaRender(true);
    p_Desc.setSupportsCudaStream(true);
#endif

    // Setup Metal render capability flags only on Apple system
#ifdef __APPLE__
    p_Desc.setSupportsMetalRender(true);
#endif

    // Important: Mist effect DOES depend on spatial neighborhood (blur)
    p_Desc.setNoSpatialAwareness(false);
}

void DreamyMistPluginFactory::describeInContext(OFX::ImageEffectDescriptor& p_Desc, OFX::ContextEnum /*p_Context*/)
{
    // Source clip only in the filter context
    // Create the mandated source clip
    ClipDescriptor* srcClip = p_Desc.defineClip(kOfxImageEffectSimpleSourceClipName);
    srcClip->addSupportedComponent(ePixelComponentRGBA);
    srcClip->setTemporalClipAccess(false);
    srcClip->setSupportsTiles(kSupportsTiles);
    srcClip->setIsMask(false);

    // Create the mandated output clip
    ClipDescriptor* dstClip = p_Desc.defineClip(kOfxImageEffectOutputClipName);
    dstClip->addSupportedComponent(ePixelComponentRGBA);
    dstClip->addSupportedComponent(ePixelComponentAlpha);
    dstClip->setSupportsTiles(kSupportsTiles);

    // Make some pages and to things in
    PageParamDescriptor* page = p_Desc.definePageParam("Controls");

    // Threshold
    DoubleParamDescriptor* threshold = p_Desc.defineDoubleParam("Threshold");
    threshold->setLabels("Threshold", "Threshold", "Threshold");
    threshold->setDefault(0.7);
    threshold->setRange(0.0, 1.0);
    threshold->setDisplayRange(0.0, 1.0);
    page->addChild(*threshold);

    // Strength
    DoubleParamDescriptor* strength = p_Desc.defineDoubleParam("Strength");
    strength->setLabels("Strength", "Strength", "Strength");
    strength->setDefault(0.5);
    strength->setRange(0.0, 5.0);
    strength->setDisplayRange(0.0, 2.0);
    page->addChild(*strength);

    // Blur Size
    DoubleParamDescriptor* blurSize = p_Desc.defineDoubleParam("BlurSize");
    blurSize->setLabels("Blur Size", "Blur Size", "Blur Size");
    blurSize->setDefault(5.0);
    blurSize->setRange(0.0, 50.0);
    blurSize->setDisplayRange(0.0, 20.0);
    page->addChild(*blurSize);
}

ImageEffect* DreamyMistPluginFactory::createInstance(OfxImageEffectHandle p_Handle, ContextEnum /*p_Context*/)
{
    return new DreamyMistPlugin(p_Handle);
}

void OFX::Plugin::getPluginIDs(PluginFactoryArray& p_FactoryArray)
{
    static DreamyMistPluginFactory dreamyMistPlugin;
    p_FactoryArray.push_back(&dreamyMistPlugin);
}
