import java.io.*;
import java.util.*;

class BankAccount {
    private String accountNumber;
    private String name;
    private double balance;

    // Constructor
    public BankAccount(String accountNumber, String name, double balance) {
        this.accountNumber = accountNumber;
        this.name = name;
        this.balance = balance;
    }

    public String getAccountNumber() {
        return accountNumber;
    }

    // Convert object data to a single line (for saving in file)
    public String toFileFormat() {
        return accountNumber + "," + name + "," + balance;
    }

    // Display account details
    public void displayAccount() {
        System.out.printf("%-15s %-20s %.2f\n", accountNumber, name, balance);
    }
}

class BankManagementSystem {
    static final String FILE_NAME = "bank_data.txt";

    // Create account
    public static void createAccount() {
        Scanner sc = new Scanner(System.in);
        System.out.print("Enter Account Number: ");
        String accNo = sc.nextLine();
        System.out.print("Enter Account Holder Name: ");
        String name = sc.nextLine();
        System.out.print("Enter Initial Balance: ");
        double balance = sc.nextDouble();

        BankAccount acc = new BankAccount(accNo, name, balance);

        try (FileWriter fw = new FileWriter(FILE_NAME, true);
             BufferedWriter bw = new BufferedWriter(fw)) {
            bw.write(acc.toFileFormat());
            bw.newLine();
            System.out.println("\nAccount created successfully!");
        } catch (IOException e) {
            System.out.println(" Error while creating account: " + e.getMessage());
        }
    }

    // Display all accounts
    public static void displayAllAccounts() {
        try (BufferedReader br = new BufferedReader(new FileReader(FILE_NAME))) {
            String line;
            System.out.println("\n=== All Accounts ===");
            System.out.printf("%-15s %-20s %s\n", "Account No", "Name", "Balance");
            System.out.println("-----------------------------------------------");
            boolean found = false;
            while ((line = br.readLine()) != null) {
                String[] data = line.split(",");
                if (data.length == 3) {
                    found = true;
                    BankAccount acc = new BankAccount(data[0], data[1], Double.parseDouble(data[2]));
                    acc.displayAccount();
                }
            }
            if (!found) System.out.println("No account records found.");
        } catch (IOException e) {
            System.out.println(" Error reading file: " + e.getMessage());
        }
    }

    // Delete account
    public static void deleteAccount() {
        Scanner sc = new Scanner(System.in);
        System.out.print("Enter Account Number to delete: ");
        String accNo = sc.nextLine();

        File inputFile = new File(FILE_NAME);
        File tempFile = new File("temp.txt");
        boolean found = false;

        try (BufferedReader br = new BufferedReader(new FileReader(inputFile));
             BufferedWriter bw = new BufferedWriter(new FileWriter(tempFile))) {

            String line;
            while ((line = br.readLine()) != null) {
                String[] data = line.split(",");
                if (!data[0].equals(accNo)) {
                    bw.write(line);
                    bw.newLine();
                } else {
                    found = true;
                }
            }

        } catch (IOException e) {
            System.out.println("Error processing file: " + e.getMessage());
            return;
        }

        if (inputFile.delete() && tempFile.renameTo(inputFile)) {
            if (found)
                System.out.println("\nAccount deleted successfully!");
            else
                System.out.println("\n Account not found!");
        } else {
            System.out.println(" Error updating file.");
        }
    }

    // Main menu
    public static void main(String[] args) {
        Scanner sc = new Scanner(System.in);
        int choice;

        do {
            System.out.println("\n====== BANK MANAGEMENT SYSTEM ======");
            System.out.println("1. Create Account");
            System.out.println("2. Display All Accounts");
            System.out.println("3. Delete Account");
            System.out.println("4. Exit");
            System.out.print("Enter your choice: ");
            choice = sc.nextInt();
            sc.nextLine(); // consume newline

            switch (choice) {
                case 1 -> createAccount();
                case 2 -> displayAllAccounts();
                case 3 -> deleteAccount();
                case 4 -> System.out.println("Exiting... Thank you!");
                default -> System.out.println("Invalid choice! Try again.");
            }
        } while (choice != 4);
    }
}
