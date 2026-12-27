#include <juce_audio_utils/juce_audio_utils.h>
#include <BinaryData.h>
using namespace juce;

struct Processor : AudioProcessor
{
    AudioBuffer<float> rec, out;
    SpinLock lock;
    std::atomic<bool> capturing { false }, previewing { false };
    std::atomic<int> length { 0 };
    std::atomic<double> bpm { 120.0 };
    double sr = 44100.0;
    int playPos = 0;

    Processor() : AudioProcessor (BusesProperties().withInput ("In", AudioChannelSet::stereo())
                                                   .withOutput ("Out", AudioChannelSet::stereo())) {}

    void prepareToPlay (double rate, int) override
    {
        if (rate != sr || rec.getNumSamples() == 0)
        {
            sr = rate;
            rec.setSize (2, (int) (sr * 30.0));   // hasta 30 s de captura
            length = 0;
        }
    }

    void processBlock (AudioBuffer<float>& buf, MidiBuffer&) override
    {
        bool playing = false;
        if (auto* head = getPlayHead())
            if (auto pos = head->getPosition())
            {
                playing = pos->getIsPlaying();
                if (auto b = pos->getBpm()) bpm = *b;
            }

        const int chans = jmin (2, buf.getNumChannels());
        if (capturing && playing)
        {
            const int start = length, n = jmin (buf.getNumSamples(), rec.getNumSamples() - start);
            for (int c = 0; c < 2; ++c)
                rec.copyFrom (c, start, buf, jmin (c, chans - 1), 0, n);
            length = start + n;
        }

        const SpinLock::ScopedTryLockType sl (lock);
        if (sl.isLocked() && previewing)
        {
            buf.clear();
            const int n = jmin (buf.getNumSamples(), out.getNumSamples() - playPos);
            for (int c = 0; c < chans; ++c)
                buf.copyFrom (c, 0, out, c, playPos, n);
            playPos += n;
            if (playPos >= out.getNumSamples()) previewing = false;
        }
    }

    // El resultado dura exactamente "beats" y termina donde empieza la voz
    bool render (double beats, float size, float curve, float lowCut, float gainDb)
    {
        const int len = length;
        int first = 0;
        while (first < len && std::abs (rec.getSample (0, first)) < 0.01f
                           && std::abs (rec.getSample (1, first)) < 0.01f) ++first;
        const int n = len - first;
        if (n <= 0) return false;

        const int tail = (int) (beats * 60.0 / bpm * sr);
        AudioBuffer<float> work (2, n + tail);
        work.clear();
        for (int c = 0; c < 2; ++c) work.copyFrom (c, 0, rec, c, first, n);
        work.reverse (0, n);

        Reverb verb;
        verb.setSampleRate (sr);
        Reverb::Parameters p;
        p.roomSize = size; p.wetLevel = 1.0f; p.dryLevel = 0.0f; p.damping = 0.4f;
        verb.setParameters (p);
        verb.processStereo (work.getWritePointer (0), work.getWritePointer (1), n + tail);
        work.reverse (0, n + tail);

        AudioBuffer<float> res (2, tail);
        for (int c = 0; c < 2; ++c)
        {
            res.copyFrom (c, 0, work, c, 0, tail);
            IIRFilter hp;
            hp.setCoefficients (IIRCoefficients::makeHighPass (sr, lowCut));
            hp.processSamples (res.getWritePointer (c), tail);
            for (int i = 0; i < tail; ++i)
                res.getWritePointer (c)[i] *= std::pow ((float) i / (float) tail, curve);
        }
        res.applyGainRamp (tail - jmin (tail, 128), jmin (tail, 128), 1.0f, 0.0f);
        const float peak = res.getMagnitude (0, tail);
        if (peak > 0.0f) res.applyGain (0.7f / peak * Decibels::decibelsToGain (gainDb));

        const SpinLock::ScopedLockType sl (lock);
        previewing = false;
        out = std::move (res);
        return true;
    }

    void preview() { const SpinLock::ScopedLockType sl (lock); playPos = 0; previewing = out.getNumSamples() > 0; }

    // Se guarda en Documentos para que FL Studio no pierda el clip
    File exportWav()
    {
        auto dir = File::getSpecialLocation (File::userDocumentsDirectory).getChildFile ("Codein FX");
        dir.createDirectory();
        auto file = dir.getNonexistentChildFile ("reverse_" + Time::getCurrentTime().formatted ("%Y%m%d_%H%M%S"), ".wav");
        auto stream = file.createOutputStream();
        if (stream == nullptr) return {};
        std::unique_ptr<AudioFormatWriter> w (WavAudioFormat().createWriterFor (stream.get(), sr, 2, 24, {}, 0));
        if (w == nullptr) return {};
        stream.release();
        w->writeFromAudioSampleBuffer (out, 0, out.getNumSamples());
        return file;
    }

    AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const String getName() const override { return "Codein FX"; }
    void releaseResources() override {}
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const String getProgramName (int) override { return {}; }
    void changeProgramName (int, const String&) override {}
    void getStateInformation (MemoryBlock&) override {}
    void setStateInformation (const void*, int) override {}
};

struct DragButton : TextButton
{
    std::function<File()> getFile;
    bool dragging = false;
    DragButton() : TextButton ("ARRASTRAR A PLAYLIST") {}
    void mouseDown (const MouseEvent& e) override { dragging = false; TextButton::mouseDown (e); }
    void mouseDrag (const MouseEvent&) override
    {
        if (dragging || ! isEnabled()) return;
        dragging = true;
        auto f = getFile();
        if (f.existsAsFile())
            DragAndDropContainer::performExternalDragDropOfFiles ({ f.getFullPathName() }, false, this);
    }
};

struct Editor : AudioProcessorEditor, Timer
{
    Processor& proc;
    Image logo = ImageCache::getFromMemory (BinaryData::logo_png, BinaryData::logo_pngSize);
    TextButton capture { "CAPTURAR" }, listen { "ESCUCHAR" };
    DragButton drag;
    Slider knobs[5];
    Label names[5];
    String status = "Pulsa CAPTURAR y reproduce la frase";

    Editor (Processor& p) : AudioProcessorEditor (p), proc (p)
    {
        const char* text[] = { "Pulsos", "Espacio", "Subida", "Corte graves", "Salida dB" };
        const double cfg[5][4] = { {1,8,1,2}, {0,1,0.01,0.85}, {0,3,0.1,1}, {40,800,1,180}, {-24,3,0.1,0} };
        for (int i = 0; i < 5; ++i)
        {
            auto& k = knobs[i];
            k.setSliderStyle (Slider::RotaryHorizontalVerticalDrag);
            k.setTextBoxStyle (Slider::TextBoxBelow, false, 70, 18);
            k.setRange (cfg[i][0], cfg[i][1], cfg[i][2]);
            k.setValue (cfg[i][3]);
            k.setColour (Slider::rotarySliderFillColourId, Colour (0xffd4149c));
            k.setColour (Slider::thumbColourId, Colours::white);
            k.onValueChange = [this] { update(); };
            names[i].setText (text[i], dontSendNotification);
            names[i].setJustificationType (Justification::centred);
            addAndMakeVisible (k);
            addAndMakeVisible (names[i]);
        }
        for (auto* b : { (TextButton*) &capture, &listen, (TextButton*) &drag })
        {
            b->setColour (TextButton::buttonColourId, Colour (0xff6d0f52));
            addAndMakeVisible (b);
        }
        capture.onClick = [this]
        {
            if (proc.capturing) { proc.capturing = false; update(); }
            else { proc.previewing = false; proc.length = 0; proc.capturing = true;
                   listen.setEnabled (false); drag.setEnabled (false); }
        };
        listen.onClick = [this] { proc.preview(); };
        drag.getFile = [this] { return proc.exportWav(); };
        listen.setEnabled (false);
        drag.setEnabled (false);
        setSize (600, 500);
        update();
        startTimerHz (10);
    }

    void update()
    {
        if (proc.capturing) return;
        const bool ok = proc.render (knobs[0].getValue(), (float) knobs[1].getValue(), (float) knobs[2].getValue(),
                                     (float) knobs[3].getValue(), (float) knobs[4].getValue());
        listen.setEnabled (ok);
        drag.setEnabled (ok);
    }

    void timerCallback() override
    {
        capture.setButtonText (proc.capturing ? "DETENER" : "CAPTURAR");
        const String secs (proc.length / proc.sr, 1);
        status = proc.capturing ? "Capturando " + secs + " s"
               : drag.isEnabled() ? "Listo: el clip debe terminar donde empieza la voz"
                                  : "Pulsa CAPTURAR y reproduce la frase";
        repaint();
    }

    void paint (Graphics& g) override
    {
        g.fillAll (Colours::black);
        g.drawImageWithin (logo, 0, 0, getWidth(), 230, RectanglePlacement::centred);
        g.setColour (Colours::white);
        g.setFont (15.0f);
        g.drawText (status + "  |  " + String (proc.bpm.load(), 1) + " BPM", 0, 232, getWidth(), 24, Justification::centred);
    }

    void resized() override
    {
        capture.setBounds (20, 265, 170, 40);
        listen.setBounds (200, 265, 170, 40);
        drag.setBounds (380, 265, 200, 40);
        for (int i = 0; i < 5; ++i)
        {
            names[i].setBounds (20 + i * 112, 325, 112, 20);
            knobs[i].setBounds (20 + i * 112, 350, 112, 120);
        }
    }
};

AudioProcessorEditor* Processor::createEditor() { return new Editor (*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Processor(); }
