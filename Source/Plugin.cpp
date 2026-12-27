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
    String kind = "reverse";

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

    // Frena el final de la frase; el clip dura exactamente "beats"
    bool renderStop (double beats, float curve, float gainDb)
    {
        int end = length;
        while (end > 0 && std::abs (rec.getSample (0, end - 1)) < 0.01f
                       && std::abs (rec.getSample (1, end - 1)) < 0.01f) --end;
        const int n = jmin (end, (int) (beats * 60.0 / bpm * sr));
        if (n < 2) return false;

        AudioBuffer<float> res (2, n);
        double read = end - n;
        for (int i = 0; i < n; ++i)
        {
            const int a = jmin ((int) read, end - 1), b = jmin (a + 1, end - 1);
            const float frac = (float) (read - (int) read);
            for (int c = 0; c < 2; ++c)
                res.setSample (c, i, rec.getSample (c, a) * (1.0f - frac) + rec.getSample (c, b) * frac);
            read += std::pow (1.0 - (double) i / n, (double) curve);   // velocidad de la cinta
        }
        const int fade = jmin (n, (int) (sr * 0.02));
        res.applyGainRamp (n - fade, fade, 1.0f, 0.0f);
        res.applyGain (Decibels::decibelsToGain (gainDb));

        const SpinLock::ScopedLockType sl (lock);
        previewing = false;
        out = std::move (res);
        return true;
    }

    // Solo ecos: el clip empieza donde empieza la palabra
    bool renderThrow (double beats, int reps, float cutoff, bool pingPong, float gainDb)
    {
        int first = 0, end = length;
        auto quiet = [this] (int i) { return std::abs (rec.getSample (0, i)) < 0.01f && std::abs (rec.getSample (1, i)) < 0.01f; };
        while (first < end && quiet (first)) ++first;
        while (end > first && quiet (end - 1)) --end;
        const int n = end - first, d = (int) (beats * 60.0 / bpm * sr);
        if (n < 2) return false;

        AudioBuffer<float> word (2, n), res (2, d * reps + n);
        res.clear();
        for (int c = 0; c < 2; ++c) word.copyFrom (c, 0, rec, c, first, n);
        const int fade = jmin (n / 2, (int) (sr * 0.005));
        word.applyGainRamp (0, fade, 0.0f, 1.0f);
        word.applyGainRamp (n - fade, fade, 1.0f, 0.0f);

        float gain = 0.8f;
        for (int r = 1; r <= reps; ++r, gain *= 0.65f)
        {
            for (int c = 0; c < 2; ++c)
            {
                IIRFilter low, high;   // cada eco sale mas oscuro
                low.setCoefficients (IIRCoefficients::makeLowPass (sr, jmin ((double) cutoff, sr * 0.45)));
                high.setCoefficients (IIRCoefficients::makeHighPass (sr, 200.0));
                low.processSamples (word.getWritePointer (c), n);
                high.processSamples (word.getWritePointer (c), n);
                const float pan = pingPong && c != (r - 1) % 2 ? 0.15f : 1.0f;
                res.addFrom (c, d * r, word, c, 0, n, gain * pan);
            }
        }
        res.applyGain (Decibels::decibelsToGain (gainDb));

        const SpinLock::ScopedLockType sl (lock);
        previewing = false;
        out = std::move (res);
        return true;
    }

    // Repite el primer trozo de la palabra; dura beats * reps
    bool renderStutter (double beats, int reps, float gate, float rise, float semis, float gainDb)
    {
        int first = 0;
        const int len = length;
        while (first < len && std::abs (rec.getSample (0, first)) < 0.01f
                           && std::abs (rec.getSample (1, first)) < 0.01f) ++first;
        const int slot = (int) (beats * 60.0 / bpm * sr), avail = len - first;
        if (avail < 2 || slot < 2) return false;

        AudioBuffer<float> res (2, slot * reps);
        res.clear();
        const int on = (int) (slot * gate), fade = jmax (1, jmin (on / 2, (int) (sr * 0.004)));
        for (int r = 0; r < reps; ++r)
        {
            const double speed = std::pow (2.0, semis * r / 12.0);   // sube o baja en cada golpe
            const float level = 1.0f - rise * (1.0f - (float) (r + 1) / reps);
            for (int i = 0; i < on; ++i)
            {
                const int pos = (int) (i * speed);
                if (pos >= avail) break;
                const float env = jmin (1.0f, (float) i / fade, (float) (on - i) / fade);
                for (int c = 0; c < 2; ++c)
                    res.setSample (c, r * slot + i, rec.getSample (c, first + pos) * env * level);
            }
        }
        res.applyGain (Decibels::decibelsToGain (gainDb));

        const SpinLock::ScopedLockType sl (lock);
        previewing = false;
        out = std::move (res);
        return true;
    }

    // Baja el tono sin cambiar la duracion (WSOLA + remuestreo)
    bool renderDemon (double semis, float drive, float cutoff, float mix, float gainDb)
    {
        int first = 0, end = length;
        auto quiet = [this] (int i) { return std::abs (rec.getSample (0, i)) < 0.01f && std::abs (rec.getSample (1, i)) < 0.01f; };
        while (first < end && quiet (first)) ++first;
        while (end > first && quiet (end - 1)) --end;
        const int n = end - first, hop = (int) (sr * 0.02), size = hop * 2, search = (int) (sr * 0.01);
        if (n < size) return false;

        const double ratio = std::pow (2.0, semis / 12.0);
        const int m = (int) (n * ratio);
        AudioBuffer<float> st (2, m + size), res (2, n);
        st.clear();
        auto at = [&] (int c, int i) { return i < n ? rec.getSample (c, first + i) : 0.0f; };

        int prev = 0;
        for (int k = 0; k * hop < m; ++k)
        {
            int pos = (int) (k * hop / ratio);
            if (k > 0)
            {
                const int target = pos;
                float best = -1.0e30f;
                for (int d = -search; d <= search; d += 2)
                {
                    if (target + d < 0) continue;
                    float score = 0.0f;
                    for (int i = 0; i < hop; i += 4) score += at (0, target + d + i) * at (0, prev + hop + i);
                    if (score > best) { best = score; pos = target + d; }
                }
            }
            prev = pos;
            for (int i = 0; i < size; ++i)
            {
                const float w = k == 0 && i < hop ? 1.0f : 0.5f - 0.5f * std::cos (MathConstants<float>::twoPi * i / size);
                for (int c = 0; c < 2; ++c) st.addSample (c, k * hop + i, at (c, pos + i) * w);
            }
        }

        const float amount = 1.0f + drive * 12.0f;
        for (int c = 0; c < 2; ++c)
        {
            auto* y = res.getWritePointer (c);
            for (int i = 0; i < n; ++i)
            {
                const double read = i * ratio;
                const int a = (int) read;
                const float frac = (float) (read - a);
                const float v = st.getSample (c, a) * (1.0f - frac) + st.getSample (c, a + 1) * frac;
                y[i] = std::tanh (v * amount) / std::tanh (amount);
            }
            IIRFilter low;
            low.setCoefficients (IIRCoefficients::makeLowPass (sr, jmin ((double) cutoff, sr * 0.45)));
            low.processSamples (y, n);
            for (int i = 0; i < n; ++i) y[i] = y[i] * mix + at (c, i) * (1.0f - mix);
        }
        const int fade = jmin (n / 2, (int) (sr * 0.005));
        res.applyGainRamp (0, fade, 0.0f, 1.0f);
        res.applyGainRamp (n - fade, fade, 1.0f, 0.0f);
        res.applyGain (Decibels::decibelsToGain (gainDb));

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
        auto file = dir.getNonexistentChildFile (kind + "_" + Time::getCurrentTime().formatted ("%Y%m%d_%H%M%S"), ".wav");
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

// 1 pulso = 1/4
static String noteName (double beats)
{
    int num = roundToInt (beats * 8.0), den = 32;
    while (num % 2 == 0 && den > 1) { num /= 2; den /= 2; }
    return String (num) + "/" + String (den);
}

// La perilla solo se detiene en las figuras de la lista
static void useNotes (Slider& k, std::vector<double> v, double start)
{
    const double top = (double) v.size() - 1.0;
    auto nearest = [v] (double x) { size_t b = 0; for (size_t i = 1; i < v.size(); ++i) if (std::abs (v[i] - x) < std::abs (v[b] - x)) b = i; return b; };
    NormalisableRange<double> range (v.front(), v.back(),
        [v, top] (double, double, double t) { return v[(size_t) roundToInt (t * top)]; },
        [nearest, top] (double, double, double x) { return nearest (x) / top; },
        [v, nearest] (double, double, double x) { return v[nearest (x)]; });
    k.textFromValueFunction = noteName;
    k.valueFromTextFunction = [] (const String& t) { return t.getDoubleValue() * 4.0 / jmax (1.0, t.fromFirstOccurrenceOf ("/", false, false).getDoubleValue()); };
    k.setNormalisableRange (range);
    k.setValue (start, dontSendNotification);
    k.updateText();
}

struct Editor : AudioProcessorEditor, Timer
{
    Processor& proc;
    Image logo = ImageCache::getFromMemory (BinaryData::logo_png, BinaryData::logo_pngSize);
    TextButton capture { "CAPTURAR" }, listen { "ESCUCHAR" };
    DragButton drag;
    Slider knobs[5];
    Label names[5];
    TextButton tabReverse { "REVERSE" }, tabStop { "TAPE STOP" }, tabThrow { "THROW" };
    Slider throwKnobs[4];
    Label throwNames[4];
    ToggleButton pingPong { "Ping-pong" };
    TextButton tabStutter { "STUTTER" };
    Slider stKnobs[6];
    Label stNames[6];
    TextButton tabDemon { "DEMON" };
    Slider dmKnobs[5];
    Label dmNames[5];
    int mode = 0;
    Slider stopKnobs[3];
    Label stopNames[3];
    String status = "Pulsa CAPTURAR y reproduce la frase";

    Editor (Processor& p) : AudioProcessorEditor (p), proc (p)
    {
        const char* text[] = { "Tiempo", "Espacio", "Subida", "Corte graves", "Salida dB" };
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
        const char* stopText[] = { "Tiempo", "Curva", "Salida dB" };
        const double stopCfg[3][4] = { {0.5,4,0.5,1}, {0.3,3,0.1,1}, {-24,6,0.1,0} };
        for (int i = 0; i < 3; ++i)
        {
            auto& k = stopKnobs[i];
            k.setSliderStyle (Slider::RotaryHorizontalVerticalDrag);
            k.setTextBoxStyle (Slider::TextBoxBelow, false, 70, 18);
            k.setRange (stopCfg[i][0], stopCfg[i][1], stopCfg[i][2]);
            k.setValue (stopCfg[i][3]);
            k.setColour (Slider::rotarySliderFillColourId, Colour (0xffd4149c));
            k.setColour (Slider::thumbColourId, Colours::white);
            k.onValueChange = [this] { update(); };
            stopNames[i].setText (stopText[i], dontSendNotification);
            stopNames[i].setJustificationType (Justification::centred);
            addChildComponent (k);
            addChildComponent (stopNames[i]);
        }
        const char* throwText[] = { "Tiempo", "Repeticiones", "Filtro Hz", "Salida dB" };
        const double throwCfg[4][4] = { {0.25,2,0.25,0.75}, {1,8,1,4}, {500,12000,10,4000}, {-24,6,0.1,0} };
        for (int i = 0; i < 4; ++i)
        {
            auto& k = throwKnobs[i];
            k.setSliderStyle (Slider::RotaryHorizontalVerticalDrag);
            k.setTextBoxStyle (Slider::TextBoxBelow, false, 70, 18);
            k.setRange (throwCfg[i][0], throwCfg[i][1], throwCfg[i][2]);
            k.setValue (throwCfg[i][3]);
            k.setColour (Slider::rotarySliderFillColourId, Colour (0xffd4149c));
            k.setColour (Slider::thumbColourId, Colours::white);
            k.onValueChange = [this] { update(); };
            throwNames[i].setText (throwText[i], dontSendNotification);
            throwNames[i].setJustificationType (Justification::centred);
            addChildComponent (k);
            addChildComponent (throwNames[i]);
        }
        pingPong.setToggleState (true, dontSendNotification);
        pingPong.onClick = [this] { update(); };
        addChildComponent (pingPong);
        const char* stText[] = { "Tiempo", "Repeticiones", "Gate", "Subida", "Pitch", "Salida dB" };
        const double stCfg[6][4] = { {0.125,1,0.125,0.25}, {2,16,1,4}, {0.2,1,0.01,0.8}, {0,1,0.01,0.3}, {-2,2,0.5,0}, {-24,6,0.1,0} };
        for (int i = 0; i < 6; ++i)
        {
            auto& k = stKnobs[i];
            k.setSliderStyle (Slider::RotaryHorizontalVerticalDrag);
            k.setTextBoxStyle (Slider::TextBoxBelow, false, 60, 18);
            k.setRange (stCfg[i][0], stCfg[i][1], stCfg[i][2]);
            k.setValue (stCfg[i][3]);
            k.setColour (Slider::rotarySliderFillColourId, Colour (0xffd4149c));
            k.setColour (Slider::thumbColourId, Colours::white);
            k.onValueChange = [this] { update(); };
            stNames[i].setText (stText[i], dontSendNotification);
            stNames[i].setJustificationType (Justification::centred);
            addChildComponent (k);
            addChildComponent (stNames[i]);
        }
        const char* dmText[] = { "Pitch", "Saturacion", "Brillo Hz", "Mezcla", "Salida dB" };
        const double dmCfg[5][4] = { {-24,-3,1,-12}, {0,1,0.01,0.3}, {1000,16000,10,7000}, {0,1,0.01,1}, {-24,6,0.1,0} };
        for (int i = 0; i < 5; ++i)
        {
            auto& k = dmKnobs[i];
            k.setSliderStyle (Slider::RotaryHorizontalVerticalDrag);
            k.setTextBoxStyle (Slider::TextBoxBelow, false, 70, 18);
            k.setRange (dmCfg[i][0], dmCfg[i][1], dmCfg[i][2]);
            k.setValue (dmCfg[i][3]);
            k.setColour (Slider::rotarySliderFillColourId, Colour (0xffd4149c));
            k.setColour (Slider::thumbColourId, Colours::white);
            k.onDragEnd = [this] { update(); };   // recalcula al soltar
            dmNames[i].setText (dmText[i], dontSendNotification);
            dmNames[i].setJustificationType (Justification::centred);
            addChildComponent (k);
            addChildComponent (dmNames[i]);
        }
        useNotes (knobs[0], { 1, 2, 4, 8 }, 2);
        useNotes (stopKnobs[0], { 0.5, 1, 2, 4 }, 1);
        useNotes (throwKnobs[0], { 0.25, 0.5, 0.75, 1, 2 }, 0.75);
        useNotes (stKnobs[0], { 0.125, 0.25, 0.5, 1 }, 0.25);
        for (auto* b : { &tabReverse, &tabStop, &tabThrow, &tabStutter, &tabDemon })
        {
            b->setColour (TextButton::buttonColourId, Colour (0xff222222));
            b->setColour (TextButton::buttonOnColourId, Colour (0xffd4149c));
            addAndMakeVisible (b);
        }
        tabReverse.setToggleState (true, dontSendNotification);
        tabReverse.onClick = [this] { setMode (0); };
        tabStop.onClick = [this] { setMode (1); };
        tabThrow.onClick = [this] { setMode (2); };
        tabStutter.onClick = [this] { setMode (3); };
        tabDemon.onClick = [this] { setMode (4); };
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
        setSize (600, 540);
        update();
        startTimerHz (10);
    }

    void setMode (int m)
    {
        mode = m;
        proc.previewing = false;
        proc.kind = m == 0 ? "reverse" : m == 1 ? "tapestop" : m == 2 ? "throw" : m == 3 ? "stutter" : "demon";
        tabReverse.setToggleState (m == 0, dontSendNotification);
        tabStop.setToggleState (m == 1, dontSendNotification);
        tabThrow.setToggleState (m == 2, dontSendNotification);
        for (int i = 0; i < 5; ++i) { knobs[i].setVisible (m == 0); names[i].setVisible (m == 0); }
        for (int i = 0; i < 3; ++i) { stopKnobs[i].setVisible (m == 1); stopNames[i].setVisible (m == 1); }
        for (int i = 0; i < 4; ++i) { throwKnobs[i].setVisible (m == 2); throwNames[i].setVisible (m == 2); }
        pingPong.setVisible (m == 2);
        tabDemon.setToggleState (m == 4, dontSendNotification);
        for (int i = 0; i < 5; ++i) { dmKnobs[i].setVisible (m == 4); dmNames[i].setVisible (m == 4); }
        tabStutter.setToggleState (m == 3, dontSendNotification);
        for (int i = 0; i < 6; ++i) { stKnobs[i].setVisible (m == 3); stNames[i].setVisible (m == 3); }
        update();
    }

    void update()
    {
        if (proc.capturing) return;
        const bool ok = mode == 4 ? proc.renderDemon (dmKnobs[0].getValue(), (float) dmKnobs[1].getValue(), (float) dmKnobs[2].getValue(),
                                                      (float) dmKnobs[3].getValue(), (float) dmKnobs[4].getValue())
                      : mode == 3 ? proc.renderStutter (stKnobs[0].getValue(), (int) stKnobs[1].getValue(), (float) stKnobs[2].getValue(),
                                                        (float) stKnobs[3].getValue(), (float) stKnobs[4].getValue(), (float) stKnobs[5].getValue())
                      : mode == 2 ? proc.renderThrow (throwKnobs[0].getValue(), (int) throwKnobs[1].getValue(), (float) throwKnobs[2].getValue(),
                                                      pingPong.getToggleState(), (float) throwKnobs[3].getValue())
                      : mode == 1 ? proc.renderStop (stopKnobs[0].getValue(), (float) stopKnobs[1].getValue(), (float) stopKnobs[2].getValue())
                                 : proc.render (knobs[0].getValue(), (float) knobs[1].getValue(), (float) knobs[2].getValue(),
                                     (float) knobs[3].getValue(), (float) knobs[4].getValue());
        listen.setEnabled (ok);
        drag.setEnabled (ok);
    }

    void timerCallback() override
    {
        capture.setButtonText (proc.capturing ? "DETENER" : "CAPTURAR");
        const String secs (proc.length / proc.sr, 1);
        status = proc.capturing ? String ("Capturando " + secs + " s")
               : drag.isEnabled() ? String (mode == 4 ? "Listo: el clip reemplaza la palabra, desde donde empieza"
                                        : mode == 3 ? "Listo: el clip termina donde empieza la palabra"
                                        : mode == 2 ? "Listo: el clip empieza donde empieza la palabra"
                                        : mode == 1 ? "Listo: el clip reemplaza el final de la frase"
                                                 : "Listo: el clip debe terminar donde empieza la voz")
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
        tabReverse.setBounds (20, 265, 108, 30);
        tabStop.setBounds (133, 265, 108, 30);
        tabThrow.setBounds (246, 265, 108, 30);
        tabStutter.setBounds (359, 265, 108, 30);
        for (int i = 0; i < 6; ++i)
        {
            stNames[i].setBounds (15 + i * 95, 370, 95, 20);
            stKnobs[i].setBounds (15 + i * 95, 395, 95, 115);
        }
        tabDemon.setBounds (472, 265, 108, 30);
        for (int i = 0; i < 5; ++i)
        {
            dmNames[i].setBounds (20 + i * 112, 370, 112, 20);
            dmKnobs[i].setBounds (20 + i * 112, 395, 112, 115);
        }
        pingPong.setBounds (250, 512, 110, 24);
        for (int i = 0; i < 4; ++i)
        {
            throwNames[i].setBounds (40 + i * 130, 370, 130, 20);
            throwKnobs[i].setBounds (40 + i * 130, 395, 130, 115);
        }
        capture.setBounds (20, 310, 170, 40);
        listen.setBounds (200, 310, 170, 40);
        drag.setBounds (380, 310, 200, 40);
        for (int i = 0; i < 5; ++i)
        {
            names[i].setBounds (20 + i * 112, 370, 112, 20);
            knobs[i].setBounds (20 + i * 112, 395, 112, 120);
        }
        for (int i = 0; i < 3; ++i)
        {
            stopNames[i].setBounds (80 + i * 160, 370, 120, 20);
            stopKnobs[i].setBounds (80 + i * 160, 395, 120, 120);
        }
    }
};

AudioProcessorEditor* Processor::createEditor() { return new Editor (*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Processor(); }
