package p3;

import javax.swing.*;
import javax.swing.border.*;
import java.awt.*;
import java.awt.event.*;
import java.util.*;

public class hopfield extends JFrame {

    private static final Color BG       = new Color(15, 15, 18);
    private static final Color CARD     = new Color(22, 22, 27);
    private static final Color BORDER_C = new Color(38, 38, 46);
    private static final Color BTN_BG   = new Color(22, 22, 27);
    private static final Color BTN_HOV  = new Color(173, 216, 230);
    private static final Color BTN_TXT  = new Color(190, 190, 200);
    private static final Color BTN_TXTH = new Color(15, 15, 18);
    private static final Color CELL_ON  = new Color(173, 216, 230);
    private static final Color CELL_OFF = new Color(20, 20, 24);
    private static final Color CELL_CUR = new Color(255, 210, 60);
    private static final Color GRID_L   = new Color(35, 35, 42);
    private static final Color TEXT_DIM = new Color(110, 110, 130);
    private static final Color TEXT_M   = new Color(200, 200, 215);
    private static final Color ACCENT   = new Color(173, 216, 230);
    private static final Color GREEN    = new Color(80, 200, 120);
    private static final Color ORANGE   = new Color(255, 165, 60);

    private static final int ROWS   = 10;
    private static final int COLS   = 10;
    private static final int N      = ROWS * COLS;
    private static final int MAX_SW = 100;
    private static final int NMS    = 8;

    private static final int[] PAT_B = {
         1, 1, 1, 1,-1,-1,-1,-1,-1,-1,
         1,-1,-1,-1, 1,-1,-1,-1,-1,-1,
         1,-1,-1,-1, 1,-1,-1,-1,-1,-1,
         1, 1, 1, 1,-1,-1,-1,-1,-1,-1,
         1,-1,-1,-1, 1,-1,-1,-1,-1,-1,
         1,-1,-1,-1, 1,-1,-1,-1,-1,-1,
         1,-1,-1,-1, 1,-1,-1,-1,-1,-1,
         1,-1,-1,-1, 1,-1,-1,-1,-1,-1,
         1, 1, 1, 1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };

    private static final int[] PAT_P = {
        -1,-1,-1,-1,-1, 1, 1, 1, 1,-1,
        -1,-1,-1,-1,-1, 1,-1,-1,-1, 1,
        -1,-1,-1,-1,-1, 1,-1,-1,-1, 1,
        -1,-1,-1,-1,-1, 1, 1, 1, 1,-1,
        -1,-1,-1,-1,-1, 1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1, 1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1, 1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1, 1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1, 1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };

    private static final int[] PAT_Z = {
         1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        -1,-1,-1,-1,-1,-1,-1,-1, 1,-1,
        -1,-1,-1,-1,-1,-1,-1, 1,-1,-1,
        -1,-1,-1,-1,-1,-1, 1,-1,-1,-1,
        -1,-1,-1,-1,-1, 1,-1,-1,-1,-1,
        -1,-1,-1,-1, 1,-1,-1,-1,-1,-1,
        -1,-1,-1, 1,-1,-1,-1,-1,-1,-1,
        -1,-1, 1,-1,-1,-1,-1,-1,-1,-1,
        -1, 1,-1,-1,-1,-1,-1,-1,-1,-1,
         1, 1, 1, 1, 1, 1, 1, 1, 1, 1
    };

    private static final String[] NAMES    = {"B", "P", "Z"};
    private static final int[][]  PATTERNS = {PAT_B, PAT_P, PAT_Z};

    private double[][] W           = new double[N][N];
    private boolean    trained     = false;
    private int        trainedCount = 0;

    private JLabel[]   trainStatusLabels = new JLabel[3];
    private JTextArea  weightArea;
    private JLabel     weightInfoLabel;

    private PixelGrid  testInputGrid;
    private PixelGrid  testOutputGrid;
    private JSlider    testNoiseSlider;
    private JLabel     testNoiseLabel;
    private JLabel     testResultLabel;
    private JLabel     neuronLabel;
    private JLabel     sweepLabel;
    private JLabel     energyLabel;
    private JLabel     statusLabel;
    private JComboBox<String> patternCombo;

    private javax.swing.Timer recallTimer;
    private int[] recallState;
    private int   curNeuron;
    private int   curSweep;
    private int   sweepCh;

    public hopfield() {
        super("Hopfield Neural Network — B / P / Z");
        setDefaultCloseOperation(EXIT_ON_CLOSE);
        setBackground(BG);
        setLayout(new BorderLayout());

        JTabbedPane tabs = new JTabbedPane();
        tabs.setBackground(CARD);
        tabs.setForeground(TEXT_M);
        tabs.setFont(new Font("SansSerif", Font.BOLD, 14));
        tabs.addTab("   Training   ", buildTrainingTab());
        tabs.addTab("   Testing    ", buildTestingTab());

        add(buildTitleBar(), BorderLayout.NORTH);
        add(tabs,            BorderLayout.CENTER);
        add(buildFooter(),   BorderLayout.SOUTH);

        setExtendedState(JFrame.MAXIMIZED_BOTH);
        setVisible(true);
        status("Training tab:  click  ⚡ Train All  or  ▶ Step by Step  to train the network.");
    }

    private JPanel buildTitleBar() {
        JPanel bar = new JPanel(new BorderLayout());
        bar.setBackground(CARD);
        bar.setBorder(new MatteBorder(0, 0, 1, 0, BORDER_C));
        JLabel t = new JLabel("  Hopfield Neural Network");
        t.setFont(new Font("SansSerif", Font.BOLD, 16));
        t.setForeground(ACCENT);
        t.setBorder(new EmptyBorder(10, 12, 10, 0));
        JLabel s = new JLabel("Recurrent Associative Memory  |  Letters: B · P · Z  ");
        s.setFont(new Font("SansSerif", Font.PLAIN, 13));
        s.setForeground(TEXT_DIM);
        s.setBorder(new EmptyBorder(10, 0, 10, 12));
        bar.add(t, BorderLayout.WEST);
        bar.add(s, BorderLayout.EAST);
        return bar;
    }

    private JPanel buildFooter() {
        JPanel f = new JPanel(new BorderLayout());
        f.setBackground(CARD);
        f.setBorder(new MatteBorder(1, 0, 0, 0, BORDER_C));
        statusLabel = new JLabel("Ready.");
        statusLabel.setFont(new Font("SansSerif", Font.PLAIN, 13));
        statusLabel.setForeground(TEXT_DIM);
        statusLabel.setBorder(new EmptyBorder(8, 18, 8, 18));
        f.add(statusLabel, BorderLayout.WEST);
        return f;
    }

    private JPanel buildTrainingTab() {
        JPanel root = new JPanel(new BorderLayout(10, 0));
        root.setBackground(BG);
        root.setBorder(new EmptyBorder(14, 14, 14, 14));
        root.add(buildPatternPreviews(), BorderLayout.CENTER);
        root.add(buildWeightPanel(),     BorderLayout.EAST);
        return root;
    }

    private JPanel buildPatternPreviews() {
        JPanel outer = new JPanel(new BorderLayout(0, 12));
        outer.setBackground(BG);

        JPanel header = new JPanel(new FlowLayout(FlowLayout.LEFT, 14, 6));
        header.setBackground(CARD);
        header.setBorder(new MatteBorder(1, 1, 1, 1, BORDER_C));

        JButton trainAll = makeBtn("⚡  Train All");
        trainAll.setForeground(ACCENT);
        trainAll.setFont(new Font("SansSerif", Font.BOLD, 14));
        trainAll.addActionListener(e -> doTrainAll());

        JButton stepBtn = makeBtn("▶  Step by Step");
        stepBtn.addActionListener(e -> doStep());

        JButton resetBtn = makeBtn("↺  Reset");
        resetBtn.addActionListener(e -> doReset());

        JLabel formulaLabel = new JLabel("  Wij = (1/N) · Σ xi·xj      N = " + N + "      Capacity ≈ " + (int)(0.138*N) + " patterns");
        formulaLabel.setFont(new Font("Monospaced", Font.PLAIN, 13));
        formulaLabel.setForeground(TEXT_DIM);

        header.add(trainAll);
        header.add(stepBtn);
        header.add(resetBtn);
        header.add(formulaLabel);

        JPanel grids = new JPanel(new GridLayout(1, 3, 12, 0));
        grids.setBackground(BG);

        for (int s = 0; s < 3; s++) {
            grids.add(buildPatternCard(s));
        }

        outer.add(header, BorderLayout.NORTH);
        outer.add(grids,  BorderLayout.CENTER);
        return outer;
    }

    private JPanel buildPatternCard(int s) {
        JPanel card = new JPanel(new BorderLayout(0, 8));
        card.setBackground(CARD);
        card.setBorder(new CompoundBorder(
            new LineBorder(BORDER_C, 1, true),
            new EmptyBorder(14, 14, 14, 14)
        ));

        JLabel nameLabel = new JLabel(NAMES[s], SwingConstants.CENTER);
        nameLabel.setFont(new Font("SansSerif", Font.BOLD, 32));
        nameLabel.setForeground(ACCENT);

        trainStatusLabels[s] = new JLabel("not stored", SwingConstants.RIGHT);
        trainStatusLabels[s].setFont(new Font("SansSerif", Font.BOLD, 12));
        trainStatusLabels[s].setForeground(TEXT_DIM);

        JPanel top = new JPanel(new BorderLayout());
        top.setBackground(CARD);
        top.add(nameLabel,          BorderLayout.WEST);
        top.add(trainStatusLabels[s], BorderLayout.EAST);

        PixelGrid pg = new PixelGrid(ROWS, COLS, PATTERNS[s], CELL_ON, CELL_OFF, GRID_L);

        card.add(top, BorderLayout.NORTH);
        card.add(pg,  BorderLayout.CENTER);
        return card;
    }

    private JPanel buildWeightPanel() {
        JPanel panel = new JPanel(new BorderLayout(0, 10));
        panel.setBackground(CARD);
        panel.setPreferredSize(new Dimension(300, 0));
        panel.setBorder(new CompoundBorder(
            new LineBorder(BORDER_C, 1, true),
            new EmptyBorder(14, 14, 14, 14)
        ));

        JLabel hdr = new JLabel("Weight Matrix W");
        hdr.setFont(new Font("SansSerif", Font.BOLD, 14));
        hdr.setForeground(TEXT_M);

        weightArea = new JTextArea("Not trained.\n\nPress Train to\nsee weights here.");
        weightArea.setEditable(false);
        weightArea.setBackground(new Color(12, 16, 12));
        weightArea.setForeground(new Color(130, 215, 130));
        weightArea.setFont(new Font("Monospaced", Font.PLAIN, 12));
        weightArea.setBorder(new EmptyBorder(8, 10, 8, 10));

        JScrollPane scroll = new JScrollPane(weightArea);
        scroll.setBorder(new LineBorder(BORDER_C, 1));
        scroll.getViewport().setBackground(new Color(12, 16, 12));

        weightInfoLabel = new JLabel(" ");
        weightInfoLabel.setFont(new Font("Monospaced", Font.PLAIN, 11));
        weightInfoLabel.setForeground(GREEN);

        panel.add(hdr,             BorderLayout.NORTH);
        panel.add(scroll,          BorderLayout.CENTER);
        panel.add(weightInfoLabel, BorderLayout.SOUTH);
        return panel;
    }

    private JPanel buildTestingTab() {
        JPanel root = new JPanel(new BorderLayout(0, 0));
        root.setBackground(BG);
        root.add(buildTestControls(), BorderLayout.NORTH);
        root.add(buildTestGrids(),    BorderLayout.CENTER);
        root.add(buildTestStats(),    BorderLayout.EAST);
        return root;
    }

    private JPanel buildTestControls() {
        JPanel bar = new JPanel(new FlowLayout(FlowLayout.CENTER, 16, 12));
        bar.setBackground(CARD);
        bar.setBorder(new MatteBorder(0, 0, 1, 0, BORDER_C));

        bar.add(lbl("Pattern:", TEXT_DIM, 13, false));

        patternCombo = new JComboBox<>(NAMES);
        patternCombo.setBackground(BTN_BG);
        patternCombo.setForeground(TEXT_M);
        patternCombo.setFont(new Font("SansSerif", Font.BOLD, 14));
        patternCombo.setFocusable(false);
        patternCombo.addActionListener(e -> loadTestPattern());
        bar.add(patternCombo);

        sep(bar);
        bar.add(lbl("Noise:", TEXT_DIM, 13, false));

        testNoiseSlider = new JSlider(0, 49, 20);
        testNoiseSlider.setBackground(CARD);
        testNoiseSlider.setPreferredSize(new Dimension(150, 26));
        testNoiseLabel = new JLabel("20%");
        testNoiseLabel.setForeground(ORANGE);
        testNoiseLabel.setFont(new Font("Monospaced", Font.BOLD, 14));
        testNoiseSlider.addChangeListener(e -> testNoiseLabel.setText(testNoiseSlider.getValue() + "%"));

        JButton noiseBtn = makeBtn("Add Noise");
        noiseBtn.addActionListener(e -> applyTestNoise());

        bar.add(testNoiseSlider);
        bar.add(testNoiseLabel);
        bar.add(noiseBtn);

        sep(bar);

        JButton recallBtn = makeBtn("▶  Recall");
        recallBtn.setForeground(ACCENT);
        recallBtn.setFont(new Font("SansSerif", Font.BOLD, 14));
        recallBtn.addActionListener(e -> startTestRecall());

        JButton stopBtn = makeBtn("■  Stop");
        stopBtn.addActionListener(e -> {
            stopRecall();
            if (recallState != null) testOutputGrid.setBipolar(recallState);
            status("Stopped.");
        });

        JButton clearBtn = makeBtn("Clear");
        clearBtn.addActionListener(e -> {
            stopRecall();
            testInputGrid.clear();
            testOutputGrid.clear();
            testResultLabel.setText(" ");
            neuronLabel.setText("Neuron: — / " + N);
            sweepLabel.setText("Sweep:  —");
            energyLabel.setText("Energy: —");
            status("Cleared.");
        });

        bar.add(recallBtn);
        bar.add(stopBtn);
        bar.add(clearBtn);
        return bar;
    }

    private JPanel buildTestGrids() {
        JPanel center = new JPanel(new GridLayout(1, 2, 6, 0));
        center.setBackground(BG);
        center.setBorder(new EmptyBorder(12, 14, 12, 6));

        testInputGrid  = new PixelGrid(ROWS, COLS, new int[N], ORANGE,  CELL_OFF, GRID_L);
        testOutputGrid = new PixelGrid(ROWS, COLS, new int[N], CELL_ON, CELL_OFF, GRID_L);

        center.add(gridCard(testInputGrid,  "INPUT  (noisy pattern)",   "Select pattern → Add Noise"));
        center.add(gridCard(testOutputGrid, "OUTPUT  (recalled pattern)", "Yellow = neuron updating now"));
        return center;
    }

    private JPanel buildTestStats() {
        JPanel panel = new JPanel(new BorderLayout(0, 12));
        panel.setBackground(CARD);
        panel.setPreferredSize(new Dimension(220, 0));
        panel.setBorder(new CompoundBorder(
            new LineBorder(BORDER_C, 1, true),
            new EmptyBorder(14, 14, 14, 14)
        ));

        JLabel hdr = new JLabel("Recall Info");
        hdr.setFont(new Font("SansSerif", Font.BOLD, 14));
        hdr.setForeground(TEXT_M);

        JPanel stats = new JPanel(new GridLayout(0, 1, 0, 10));
        stats.setBackground(CARD);

        neuronLabel = statLbl("Neuron: — / " + N, CELL_CUR);
        sweepLabel  = statLbl("Sweep:  —",         TEXT_DIM);
        energyLabel = statLbl("Energy: —",         ACCENT);

        testResultLabel = new JLabel(" ", SwingConstants.CENTER);
        testResultLabel.setFont(new Font("SansSerif", Font.BOLD, 28));
        testResultLabel.setForeground(GREEN);
        testResultLabel.setBorder(new CompoundBorder(
            new LineBorder(BORDER_C, 1, true),
            new EmptyBorder(16, 16, 16, 16)
        ));

        JLabel resultHdr = new JLabel("Best match:", SwingConstants.CENTER);
        resultHdr.setFont(new Font("SansSerif", Font.PLAIN, 12));
        resultHdr.setForeground(TEXT_DIM);

        stats.add(neuronLabel);
        stats.add(sweepLabel);
        stats.add(energyLabel);

        panel.add(hdr,         BorderLayout.NORTH);
        panel.add(stats,       BorderLayout.CENTER);

        JPanel bottom = new JPanel(new BorderLayout(0, 4));
        bottom.setBackground(CARD);
        bottom.add(resultHdr,      BorderLayout.NORTH);
        bottom.add(testResultLabel, BorderLayout.CENTER);
        panel.add(bottom,      BorderLayout.SOUTH);
        return panel;
    }

    private JPanel gridCard(PixelGrid pg, String title, String sub) {
        JPanel card = new JPanel(new BorderLayout(0, 6));
        card.setBackground(CARD);
        card.setBorder(new CompoundBorder(
            new LineBorder(BORDER_C, 1, true),
            new EmptyBorder(12, 12, 12, 12)
        ));
        JLabel t = lbl(title, TEXT_M,   13, true);
        JLabel s = lbl(sub,   TEXT_DIM, 11, false);
        JPanel hdr = new JPanel(new GridLayout(2, 1));
        hdr.setBackground(CARD);
        hdr.add(t); hdr.add(s);
        card.add(hdr, BorderLayout.NORTH);
        card.add(pg,  BorderLayout.CENTER);
        return card;
    }

    private void doTrainAll() {
        W = new double[N][N];
        trainedCount = 0;
        for (int s = 0; s < PATTERNS.length; s++) {
            hebbAdd(PATTERNS[s]);
            trainedCount++;
        }
        trained = true;
        for (int s = 0; s < 3; s++) {
            trainStatusLabels[s].setText("STORED ✓");
            trainStatusLabels[s].setForeground(GREEN);
        }
        updateWeightDisplay();
        status("All patterns trained ✓  — Switch to Testing tab.");
    }

    private void doStep() {
        if (trainedCount >= PATTERNS.length) {
            status("All patterns trained. Click Reset to start over.");
            return;
        }
        int s = trainedCount;
        hebbAdd(PATTERNS[s]);
        trainedCount++;
        trainStatusLabels[s].setText("STORED ✓");
        trainStatusLabels[s].setForeground(GREEN);
        if (trainedCount == PATTERNS.length) trained = true;
        updateWeightDisplay();
        status("Pattern '" + NAMES[s] + "' added.  W[0][1]=" +
               String.format("%.4f", W[0][1]) + "  W[0][9]=" +
               String.format("%.4f", W[0][9]) +
               (trained ? "   All done ✓" : "   Press Step again for next pattern."));
    }

    private void doReset() {
        stopRecall();
        W = new double[N][N];
        trained = false;
        trainedCount = 0;
        for (int s = 0; s < 3; s++) {
            trainStatusLabels[s].setText("not stored");
            trainStatusLabels[s].setForeground(TEXT_DIM);
        }
        weightArea.setText("Not trained.\n\nPress Train to\nsee weights here.");
        weightInfoLabel.setText(" ");
        testInputGrid.clear();
        testOutputGrid.clear();
        testResultLabel.setText(" ");
        neuronLabel.setText("Neuron: — / " + N);
        sweepLabel.setText("Sweep:  —");
        energyLabel.setText("Energy: —");
        status("Reset. Train the network again.");
    }

    private void hebbAdd(int[] pat) {
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++)
                if (i != j) W[i][j] += (1.0 / N) * pat[i] * pat[j];
    }

    private void updateWeightDisplay() {
        StringBuilder sb = new StringBuilder();
        sb.append("Patterns trained: ").append(trainedCount).append(" / 3\n\n");
        sb.append("Wij = (1/N) * SUM_s [ xi(s)*xj(s) ]\n");
        sb.append("N=").append(N).append("   Wii=0\n\n");
        sb.append("Sample (neurons 0..4):\n");
        sb.append("        ");
        for (int j = 0; j < 5; j++) sb.append(String.format(" s%d    ", j));
        sb.append("\n");
        for (int i = 0; i < 5; i++) {
            sb.append(String.format("s%d  ", i));
            for (int j = 0; j < 5; j++) sb.append(String.format("%+6.3f ", W[i][j]));
            sb.append("\n");
        }
        sb.append("\nStability:\n");
        for (int s = 0; s < trainedCount; s++) {
            sb.append("  '").append(NAMES[s]).append("': ")
              .append(isStable(PATTERNS[s]) ? "STABLE ✓" : "unstable !").append("\n");
        }
        weightArea.setText(sb.toString());
        weightArea.setCaretPosition(0);
        weightInfoLabel.setText(trained ? "W matrix ready ✓" : trainedCount + " / 3 patterns loaded");
    }

    private boolean isStable(int[] pat) {
        for (int i = 0; i < N; i++) {
            double h = 0; for (int j = 0; j < N; j++) h += W[i][j] * pat[j];
            if ((h >= 0 ? 1 : -1) != pat[i]) return false;
        }
        return true;
    }

    private void loadTestPattern() {
        stopRecall();
        int s = patternCombo.getSelectedIndex();
        testInputGrid.setBipolar(PATTERNS[s]);
        testOutputGrid.clear();
        testResultLabel.setText(" ");
        neuronLabel.setText("Neuron: — / " + N);
        sweepLabel.setText("Sweep:  —");
        energyLabel.setText("Energy: —");
        status("Pattern '" + NAMES[s] + "' loaded. Set noise level and click Add Noise, then Recall.");
    }

    private void applyTestNoise() {
        if (!trained) { status("Train the network first!"); return; }
        int s     = patternCombo.getSelectedIndex();
        int pct   = testNoiseSlider.getValue();
        int flips = Math.max(1, N * pct / 100);
        int[] st  = PATTERNS[s].clone();
        ArrayList<Integer> idx = new ArrayList<>();
        for (int i = 0; i < N; i++) idx.add(i);
        Collections.shuffle(idx);
        for (int k = 0; k < flips; k++) { int i = idx.get(k); st[i] *= -1; }
        testInputGrid.setBipolar(st);
        testOutputGrid.clear();
        testResultLabel.setText(" ");
        status("'" + NAMES[s] + "'  +  " + pct + "% noise (" + flips + " neurons flipped). Click Recall.");
    }

    private void startTestRecall() {
        if (!trained) {
            JOptionPane.showMessageDialog(this, "Train the network first!\nGo to Training tab.", "Not Trained", JOptionPane.WARNING_MESSAGE);
            return;
        }
        int[] noisy = testInputGrid.getState();
        int on = 0; for (int v : noisy) if (v == 1) on++;
        if (on < 2) { status("Load a pattern first (select from dropdown)."); return; }
        stopRecall();
        recallState = new int[N];
        for (int i = 0; i < N; i++) recallState[i] = noisy[i] == 1 ? 1 : -1;
        testOutputGrid.setBipolar(recallState);
        curNeuron = 0; curSweep = 1; sweepCh = 0;
        recallTimer = new javax.swing.Timer(NMS, e -> tick());
        recallTimer.start();
        status("Recalling...  Sweep 1 / " + MAX_SW);
    }

    private void tick() {
        int i = curNeuron;
        double h = 0; for (int j = 0; j < N; j++) h += W[i][j] * recallState[j];
        int nv = h >= 0 ? 1 : -1;
        if (nv != recallState[i]) { recallState[i] = nv; sweepCh++; }
        testOutputGrid.setHighlight(recallState, i);
        neuronLabel.setText("Neuron: " + (i + 1) + " / " + N);
        sweepLabel.setText("Sweep:  " + curSweep);
        double e = 0;
        for (int a = 0; a < N; a++) for (int b = 0; b < N; b++) e += W[a][b] * recallState[a] * recallState[b];
        energyLabel.setText(String.format("Energy: %.2f", -0.5 * e));
        curNeuron++;
        if (curNeuron >= N) {
            curNeuron = 0;
            if (sweepCh == 0 || curSweep >= MAX_SW) {
                stopRecall();
                testOutputGrid.setBipolar(recallState);
                String match = closest(recallState);
                testResultLabel.setText(match);
                status("Converged in " + curSweep + " sweep(s).  Best match: " + match);
                neuronLabel.setText("Done");
            } else {
                sweepCh = 0; curSweep++;
                status("Recalling...  Sweep " + curSweep + " / " + MAX_SW);
            }
        }
    }

    private void stopRecall() {
        if (recallTimer != null) { recallTimer.stop(); recallTimer = null; }
    }

    private String closest(int[] bp) {
        int best = 0, bd = Integer.MAX_VALUE;
        for (int s = 0; s < PATTERNS.length; s++) {
            int d = 0; for (int i = 0; i < N; i++) if (bp[i] != PATTERNS[s][i]) d++;
            d = Math.min(d, N - d); if (d < bd) { bd = d; best = s; }
        }
        return NAMES[best] + "  (" + (int)(100.0 * (1.0 - (double)bd / N)) + "%)";
    }

    private void status(String m) { statusLabel.setText(m); }

    private JLabel lbl(String t, Color c, int sz, boolean bold) {
        JLabel l = new JLabel(t);
        l.setForeground(c);
        l.setFont(new Font("SansSerif", bold ? Font.BOLD : Font.PLAIN, sz));
        return l;
    }

    private JLabel statLbl(String t, Color c) {
        JLabel l = new JLabel(t);
        l.setFont(new Font("Monospaced", Font.PLAIN, 13));
        l.setForeground(c);
        return l;
    }

    private JButton makeBtn(String t) {
        JButton b = new JButton(t);
        b.setFont(new Font("SansSerif", Font.PLAIN, 13));
        b.setBackground(BTN_BG); b.setForeground(BTN_TXT);
        b.setFocusPainted(false); b.setOpaque(true);
        b.setCursor(Cursor.getPredefinedCursor(Cursor.HAND_CURSOR));
        b.setBorder(new CompoundBorder(new LineBorder(BORDER_C, 1, true), new EmptyBorder(7, 16, 7, 16)));
        b.addMouseListener(new MouseAdapter() {
            public void mouseEntered(MouseEvent e) {
                b.setBackground(BTN_HOV); b.setForeground(BTN_TXTH);
                b.setBorder(new CompoundBorder(new LineBorder(BTN_HOV, 1, true), new EmptyBorder(7, 16, 7, 16)));
            }
            public void mouseExited(MouseEvent e) {
                b.setBackground(BTN_BG); b.setForeground(BTN_TXT);
                b.setBorder(new CompoundBorder(new LineBorder(BORDER_C, 1, true), new EmptyBorder(7, 16, 7, 16)));
            }
        });
        return b;
    }

    private void sep(JPanel p) {
        JSeparator s = new JSeparator(JSeparator.VERTICAL);
        s.setPreferredSize(new Dimension(1, 26));
        s.setForeground(BORDER_C);
        p.add(s);
    }

    public static void main(String[] args) {
        SwingUtilities.invokeLater(hopfield::new);
    }
}

class PixelGrid extends JPanel {
    private final int   rows, cols;
    private       int[] state;
    private final Color on, off, gridC;
    private int hl = -1;

    PixelGrid(int rows, int cols, int[] bp, Color on, Color off, Color gridC) {
        this.rows = rows; this.cols = cols;
        this.state = bp.clone();
        this.on = on; this.off = off; this.gridC = gridC;
        setBackground(off);
    }

    public int[] getState()                    { return state.clone(); }
    public void  setBipolar(int[] bp)          { state = bp.clone(); hl = -1; repaint(); }
    public void  setHighlight(int[] bp, int h) { state = bp.clone(); hl = h;  repaint(); }
    public void  clear()                       { Arrays.fill(state, -1); hl = -1; repaint(); }

    @Override
    protected void paintComponent(Graphics g) {
        super.paintComponent(g);
        int w = getWidth(), h = getHeight();
        int px = Math.min(w / cols, h / rows);
        if (px < 1) px = 1;
        int ox = (w - px * cols) / 2;
        int oy = (h - px * rows) / 2;
        for (int i = 0; i < state.length; i++) {
            int x = ox + (i % cols) * px;
            int y = oy + (i / cols) * px;
            if (i == hl) g.setColor(new Color(255, 210, 60));
            else         g.setColor(state[i] == 1 ? on : off);
            g.fillRect(x, y, px, px);
        }
        g.setColor(gridC);
        for (int c = 0; c <= cols; c++) g.drawLine(ox + c * px, oy, ox + c * px, oy + rows * px);
        for (int r = 0; r <= rows; r++) g.drawLine(ox, oy + r * px, ox + cols * px, oy + r * px);
    }
}