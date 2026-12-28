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
    ValueTree state { "CodeinFX" };
    CriticalSection stateLock;
    std::atomic<int> stateVersion { 0 };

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
    bool render (double beats, float size, float curve, float lowCut, float gainDb, float wide)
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
        auto* l = res.getWritePointer (0);
        auto* r = res.getWritePointer (1);
        std::vector<float> mid ((size_t) tail);
        for (int i = 0; i < tail; ++i) mid[(size_t) i] = 0.5f * (l[i] + r[i]);
        const int haas = (int) (sr * 0.012);
        for (int i = 0; i < tail; ++i)
        {
            const float side = 0.5f * (l[i] - r[i]) * (1.0f + wide * 1.5f)
                             + (i >= haas ? mid[(size_t) (i - haas)] * wide * 0.6f : 0.0f);
            l[i] = mid[(size_t) i] + side;
            r[i] = mid[(size_t) i] - side;
        }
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
    bool renderStutter (double beats, int reps, float gate, float rise, float semis, float gainDb, bool ping)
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
                    res.setSample (c, r * slot + i, rec.getSample (c, first + pos) * env * level * (ping && c != r % 2 ? 0.15f : 1.0f));
            }
        }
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
    void getStateInformation (MemoryBlock& data) override
    {
        const ScopedLock sl (stateLock);
        if (auto xml = state.createXml()) copyXmlToBinary (*xml, data);
    }
    void setStateInformation (const void* data, int bytes) override
    {
        if (auto xml = getXmlFromBinary (data, bytes))
        {
            const ScopedLock sl (stateLock);
            state = ValueTree::fromXml (*xml);
            ++stateVersion;
        }
    }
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

struct Knob : Slider
{
    std::vector<double> notes;
    float turn = 0.0f;
    void mouseWheelMove (const MouseEvent& e, const MouseWheelDetails& w) override
    {
        if (notes.empty()) { Slider::mouseWheelMove (e, w); return; }
        turn += w.isReversed ? -w.deltaY : w.deltaY;
        if (std::abs (turn) < 0.1f) return;
        int i = 0;
        while (i + 1 < (int) notes.size() && notes[(size_t) i] < getValue()) ++i;
        i = jlimit (0, (int) notes.size() - 1, i + (turn > 0 ? 1 : -1));
        turn = 0.0f;
        setValue (notes[(size_t) i], sendNotificationSync);
    }
};

// La perilla solo se detiene en las figuras de la lista
static void useNotes (Knob& k, std::vector<double> v, double start)
{
    k.notes = v;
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

static const Colour neon (0xffe815d8), deep (0xff5a0a78);

struct Liquid : LookAndFeel_V4
{
    Liquid()
    {
        setColour (Slider::textBoxOutlineColourId, neon.withAlpha (0.7f));
        setColour (Slider::textBoxBackgroundColourId, Colour (0xff12021a));
        setColour (ToggleButton::tickColourId, neon);
    }

    void drawRotarySlider (Graphics& g, int x, int y, int w, int h, float pos, float a0, float a1, Slider& s) override
    {
        const float d = (float) jmin (w, h - 14), r = d * 0.5f - 7.0f;
        const float cx = x + w * 0.5f, cy = y + d * 0.5f;
        const float wave = s.getProperties().getWithDefault ("w", 0.0f);
        const float t = (float) std::fmod (Time::getMillisecondCounterHiRes() * 0.001, 1000.0) + s.getX() * 0.037f;

        Path glass;
        glass.addEllipse (cx - r, cy - r, r * 2, r * 2);
        g.setColour (Colour (0xff0d0212));
        g.fillPath (glass);
        {
            Graphics::ScopedSaveState state (g);
            g.reduceClipRegion (glass);
            const float level = cy + r - pos * r * 2.0f, amp = 1.5f + wave * 7.0f;
            Path liquid;
            liquid.startNewSubPath (cx - r, cy + r);
            for (float i = -r; i <= r; i += 3.0f)
                liquid.lineTo (cx + i, level + amp * std::sin (i * 0.11f + t * 2.5f) + wave * i * 0.25f * std::sin (t * 6.0f));
            liquid.lineTo (cx + r, cy + r);
            liquid.closeSubPath();
            g.setGradientFill (ColourGradient (neon.withAlpha (0.9f), cx, level, deep, cx, cy + r, false));
            g.fillPath (liquid);
            for (int i = 0; i < 9; ++i)   // burbujas que suben
            {
                const float ph = std::fmod (t * (0.22f + 0.04f * (i % 4)) + i * 0.137f, 1.0f);
                const float bs = 2.5f + (i % 3) * 2.0f + wave * 2.0f;
                const float bx = cx + std::sin (i * 2.4f) * r * 0.65f + std::sin (t * 2.0f + i) * 2.5f;
                const float by = cy + r - ph * (cy + r - level);
                if (by > level + bs)
                {
                    g.setColour (Colour (0xffff9af5).withAlpha (0.35f));
                    g.fillEllipse (bx, by, bs, bs);
                    g.setColour (Colours::white.withAlpha (0.85f));
                    g.drawEllipse (bx, by, bs, bs, 0.8f);
                    g.fillEllipse (bx + bs * 0.2f, by + bs * 0.2f, bs * 0.25f, bs * 0.25f);
                }
            }
            g.setGradientFill (ColourGradient (Colours::transparentBlack, cx, cy, Colours::black.withAlpha (0.65f), cx + r, cy, true));
            g.fillEllipse (cx - r, cy - r, r * 2, r * 2);
            g.setColour (Colours::white.withAlpha (0.6f));
            for (int i = 0; i < 3; ++i)   // destellos
                g.fillEllipse (cx + std::sin (t * 0.7f + i * 2.1f) * r * 0.6f, jmax (level + 6.0f, cy + r * 0.3f * i) , 2.0f, 2.0f);
        }
        g.setColour (Colours::white.withAlpha (0.2f));
        g.fillEllipse (cx - r * 0.6f, cy - r * 0.75f, r * 0.7f, r * 0.3f);

        Path arc;
        arc.addCentredArc (cx, cy, r + 3, r + 3, 0, a0, a0 + pos * (a1 - a0), true);
        g.setColour (neon.withAlpha (0.25f));
        g.strokePath (arc, PathStrokeType (8.0f));
        g.setColour (neon);
        g.strokePath (arc, PathStrokeType (3.0f));
        g.setColour (neon.withAlpha (0.5f));
        g.strokePath (glass, PathStrokeType (1.5f));
        const float a = a0 + pos * (a1 - a0);
        g.setColour (Colours::white);
        g.fillEllipse (cx + std::sin (a) * (r + 3) - 4, cy - std::cos (a) * (r + 3) - 4, 8, 8);

        for (int i = 0; i < 2; ++i)   // goteo
        {
            const float ph = std::fmod (t * (0.17f + 0.08f * i) + i * 0.5f, 1.0f);
            const float dx = cx + (i == 0 ? -r * 0.45f : r * 0.35f) + wave * 3.0f;
            const float top = cy + r * 0.86f, size = 2.5f + 3.0f * jmin (ph / 0.8f, 1.0f);
            const float fall = ph > 0.8f ? (ph - 0.8f) * 90.0f : 0.0f;
            g.setColour (neon.withAlpha (ph > 0.8f ? 1.0f - (ph - 0.8f) * 5.0f : 0.95f));
            g.fillEllipse (dx - size * 0.5f, top + size * 0.6f + fall, size, size * 1.3f);
        }
    }

    void drawButtonBackground (Graphics& g, Button& b, const Colour&, bool over, bool down) override
    {
        const auto box = b.getLocalBounds().toFloat().reduced (3.0f, 4.0f);
        const bool lit = b.getToggleState() || down;
        const float t = (float) std::fmod (Time::getMillisecondCounterHiRes() * 0.001, 1000.0) + b.getX() * 0.021f;
        const float alpha = b.isEnabled() ? 1.0f : 0.35f;
        Path shape;
        shape.addRoundedRectangle (box, 10.0f);

        g.setColour (neon.withAlpha ((lit ? 0.3f : 0.12f) * alpha));
        g.strokePath (shape, PathStrokeType (7.0f));
        g.setGradientFill (ColourGradient (Colour (0xff3a0b4c), 0, box.getY(), Colour (0xff0d0212), 0, box.getBottom(), false));
        g.fillPath (shape);
        {
            Graphics::ScopedSaveState state (g);
            g.reduceClipRegion (shape);
            for (int layer = 0; layer < 2; ++layer)
            {
                const float level = box.getY() + box.getHeight() * ((lit ? 0.18f : over ? 0.45f : 0.62f) + layer * 0.14f);
                Path wave;
                wave.startNewSubPath (box.getX(), box.getBottom());
                for (float x = box.getX(); x <= box.getRight() + 4.0f; x += 4.0f)
                    wave.lineTo (x, level + 3.5f * std::sin (x * 0.06f + t * (layer == 0 ? 2.2f : -3.0f)));
                wave.lineTo (box.getRight(), box.getBottom());
                wave.closeSubPath();
                g.setGradientFill (ColourGradient (neon.withAlpha ((lit ? 0.9f : 0.55f) * alpha), 0, level,
                                                   deep.withAlpha (0.8f * alpha), 0, box.getBottom(), false));
                g.fillPath (wave);
            }
            for (int i = 0; i < 10; ++i)   // particulas
            {
                const float ph = std::fmod (t * (0.2f + 0.05f * (i % 3)) + i * 0.173f, 1.0f);
                const float size = 1.5f + (i % 3);
                g.setColour (Colours::white.withAlpha ((1.0f - ph) * 0.8f * alpha));
                g.fillEllipse (box.getX() + std::fmod (i * 0.618f, 1.0f) * box.getWidth() + std::sin (t + i) * 4.0f,
                               box.getBottom() - ph * box.getHeight(), size, size);
            }
        }
        g.setGradientFill (ColourGradient (Colours::white.withAlpha (0.28f * alpha), 0, box.getY(),
                                           Colours::transparentWhite, 0, box.getCentreY(), false));
        g.fillRoundedRectangle (box.reduced (5.0f, 3.0f).withHeight (box.getHeight() * 0.38f), 7.0f);
        g.setColour (neon.withAlpha ((lit ? 1.0f : 0.75f) * alpha));
        g.strokePath (shape, PathStrokeType (lit ? 2.5f : 1.3f));
    }
};

struct Editor : AudioProcessorEditor, Timer
{
    Processor& proc;
    Liquid liquidLook;
    Image art = ImageCache::getFromMemory (BinaryData::art_jpg, BinaryData::art_jpgSize);
    Image foot = ImageCache::getFromMemory (BinaryData::foot_jpg, BinaryData::foot_jpgSize);
    ~Editor() override { setLookAndFeel (nullptr); }
    TextButton capture { "CAPTURAR" }, listen { "ESCUCHAR" };
    DragButton drag;
    Knob knobs[6];
    Label names[6];
    TextButton tabReverse { "REVERSE" }, tabStop { "TAPE STOP" }, tabThrow { "THROW" };
    Knob throwKnobs[4];
    Label throwNames[4];
    ToggleButton pingPong { "Ping-pong" };
    TextButton tabStutter { "STUTTER" };
    Knob stKnobs[6];
    Label stNames[6];
    ToggleButton stPing { "Ping-pong" };
    int mode = 0;
    Knob stopKnobs[3];
    Label stopNames[3];
    String status = "Pulsa CAPTURAR y reproduce la frase";

    Editor (Processor& p) : AudioProcessorEditor (p), proc (p)
    {
        const char* text[] = { "Tiempo", "Espacio", "Subida", "Corte graves", "Salida dB", "Espacialidad" };
        const double cfg[6][4] = { {1,8,1,2}, {0,1,0.01,0.85}, {0,3,0.1,1}, {40,800,1,180}, {-24,3,0.1,0}, {0,1,0.01,0.5} };
        for (int i = 0; i < 6; ++i)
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
        stPing.onClick = [this] { update(); };
        addChildComponent (stPing);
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
        useNotes (knobs[0], { 1, 2, 4, 8 }, 2);
        useNotes (stopKnobs[0], { 0.5, 1, 2, 4 }, 1);
        useNotes (throwKnobs[0], { 0.25, 0.5, 0.75, 1, 2 }, 0.75);
        useNotes (stKnobs[0], { 0.125, 0.25, 0.5, 1 }, 0.25);
        for (auto* b : { &tabReverse, &tabStop, &tabThrow, &tabStutter })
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
        setLookAndFeel (&liquidLook);
        setSize (760, 700);
        load();
        startTimerHz (30);
    }

    void setMode (int m)
    {
        mode = m;
        proc.previewing = false;
        proc.kind = m == 0 ? "reverse" : m == 1 ? "tapestop" : m == 2 ? "throw" : "stutter";
        tabReverse.setToggleState (m == 0, dontSendNotification);
        tabStop.setToggleState (m == 1, dontSendNotification);
        tabThrow.setToggleState (m == 2, dontSendNotification);
        for (int i = 0; i < 6; ++i) { knobs[i].setVisible (m == 0); names[i].setVisible (m == 0); }
        for (int i = 0; i < 3; ++i) { stopKnobs[i].setVisible (m == 1); stopNames[i].setVisible (m == 1); }
        for (int i = 0; i < 4; ++i) { throwKnobs[i].setVisible (m == 2); throwNames[i].setVisible (m == 2); }
        pingPong.setVisible (m == 2);
        stPing.setVisible (m == 3);
        tabStutter.setToggleState (m == 3, dontSendNotification);
        for (int i = 0; i < 6; ++i) { stKnobs[i].setVisible (m == 3); stNames[i].setVisible (m == 3); }
        update();
    }

    int seenVersion = 0;

    std::vector<std::pair<String, Slider*>> allKnobs()
    {
        std::vector<std::pair<String, Slider*>> v;
        for (int i = 0; i < 6; ++i) v.push_back ({ "rev" + String (i), &knobs[i] });
        for (int i = 0; i < 3; ++i) v.push_back ({ "stop" + String (i), &stopKnobs[i] });
        for (int i = 0; i < 4; ++i) v.push_back ({ "throw" + String (i), &throwKnobs[i] });
        for (int i = 0; i < 6; ++i) v.push_back ({ "st" + String (i), &stKnobs[i] });
        return v;
    }

    void save()
    {
        const ScopedLock sl (proc.stateLock);
        for (auto& k : allKnobs()) proc.state.setProperty (k.first, k.second->getValue(), nullptr);
        proc.state.setProperty ("throwPing", pingPong.getToggleState(), nullptr);
        proc.state.setProperty ("stPing", stPing.getToggleState(), nullptr);
        proc.state.setProperty ("mode", mode, nullptr);
    }

    void load()
    {
        int m = 0;
        {
            const ScopedLock sl (proc.stateLock);
            seenVersion = proc.stateVersion;
            for (auto& k : allKnobs())
                k.second->setValue (proc.state.getProperty (k.first, k.second->getValue()), dontSendNotification);
            pingPong.setToggleState (proc.state.getProperty ("throwPing", true), dontSendNotification);
            stPing.setToggleState (proc.state.getProperty ("stPing", false), dontSendNotification);
            m = jlimit (0, 3, (int) proc.state.getProperty ("mode", 0));
        }
        setMode (m);
    }

    void update()
    {
        save();
        if (proc.capturing) return;
        const bool ok = mode == 3 ? proc.renderStutter (stKnobs[0].getValue(), (int) stKnobs[1].getValue(), (float) stKnobs[2].getValue(),
                                                        (float) stKnobs[3].getValue(), (float) stKnobs[4].getValue(), (float) stKnobs[5].getValue(), stPing.getToggleState())
                      : mode == 2 ? proc.renderThrow (throwKnobs[0].getValue(), (int) throwKnobs[1].getValue(), (float) throwKnobs[2].getValue(),
                                                      pingPong.getToggleState(), (float) throwKnobs[3].getValue())
                      : mode == 1 ? proc.renderStop (stopKnobs[0].getValue(), (float) stopKnobs[1].getValue(), (float) stopKnobs[2].getValue())
                                 : proc.render (knobs[0].getValue(), (float) knobs[1].getValue(), (float) knobs[2].getValue(),
                                     (float) knobs[3].getValue(), (float) knobs[4].getValue(), (float) knobs[5].getValue());
        listen.setEnabled (ok);
        drag.setEnabled (ok);
    }

    void timerCallback() override
    {
        if (seenVersion != proc.stateVersion) load();
        capture.setButtonText (proc.capturing ? "DETENER" : "CAPTURAR");
        const String secs (proc.length / proc.sr, 1);
        status = proc.capturing ? String ("Capturando " + secs + " s")
               : drag.isEnabled() ? String (mode == 3 ? "Listo: el clip termina donde empieza la palabra"
                                        : mode == 2 ? "Listo: el clip empieza donde empieza la palabra"
                                        : mode == 1 ? "Listo: el clip reemplaza el final de la frase"
                                                 : "Listo: el clip debe terminar donde empieza la voz")
                                  : "Pulsa CAPTURAR y reproduce la frase";
        repaint (0, 270, getWidth(), 28);
        for (auto* child : getChildren())
            if (auto* btn = dynamic_cast<TextButton*> (child)) btn->repaint();
        for (auto* child : getChildren())
            if (auto* k = dynamic_cast<Slider*> (child); k != nullptr && k->isVisible())
            {
                auto& pr = k->getProperties();
                const float now = (float) k->valueToProportionOfLength (k->getValue());
                const float moved = std::abs (now - (float) pr.getWithDefault ("p", now));
                pr.set ("w", jmin (1.0f, (float) pr.getWithDefault ("w", 0.0f) * 0.92f + moved * 4.0f));
                pr.set ("p", now);
                k->repaint();
            }
    }

    void paint (Graphics& g) override
    {
        g.fillAll (Colours::black);
        g.drawImageAt (art, 0, 0);
        g.drawImageAt (foot, 0, 644);
        g.setColour (Colours::white);
        g.setFont (15.0f);
        g.drawText (status + "  |  " + String (proc.bpm.load(), 1) + " BPM", 0, 272, getWidth(), 24, Justification::centred);
    }

    void resized() override
    {
        Button* tabs[] = { &tabReverse, &tabStop, &tabThrow, &tabStutter };
        for (int i = 0; i < 4; ++i) tabs[i]->setBounds (20 + i * 182, 302, 174, 42);
        capture.setBounds (20, 355, 225, 48);
        listen.setBounds (265, 355, 225, 48);
        drag.setBounds (510, 355, 230, 48);
        auto row = [] (Slider* k, Label* n, int count)
        {
            const int w = 732 / jmax (count, 5), x0 = (760 - w * count) / 2;
            for (int i = 0; i < count; ++i)
            {
                n[i].setBounds (x0 + i * w, 420, w, 20);
                k[i].setBounds (x0 + i * w, 442, w, 165);
            }
        };
        row (knobs, names, 6);
        row (stopKnobs, stopNames, 3);
        row (throwKnobs, throwNames, 4);
        row (stKnobs, stNames, 6);
        pingPong.setBounds (330, 614, 110, 24);
        stPing.setBounds (330, 614, 110, 24);
    }
};

AudioProcessorEditor* Processor::createEditor() { return new Editor (*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Processor(); }
