<?php
if ($_SERVER["REQUEST_METHOD"] == "POST") {
    $budget = escapeshellarg($_POST['budget']);
    $role = escapeshellarg($_POST['role']);

    // Path to your Python executable and script
    $python = "C:\\Users\\user\\AppData\\Local\\Microsoft\\WindowsApps\\python3.12.exe";
    $script = "C:\\xampp\\htdocs\\crickscout\\src\\recommend_best_players.py";

    // Run Python script with arguments
    $command = "$python $script $budget $role";
    $output = shell_exec($command);

    echo "<h2>🏏 Recommended Players</h2>";
    echo "<pre style='background:#111; color:white; padding:15px; border-radius:10px;'>$output</pre>";
} else {
    echo "⚠️ Please submit the form properly.";
}
?>
